"""Local visual alignment of legacy advertisement crops with source PDF pages.

Location evidence only: a matching bitmap is not proof that a region is an ad.
Never writes training labels, accepts crops, or extracts archive entries onto disk.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path, PurePosixPath
import io,re,time,unicodedata,zipfile,math
import cv2,fitz,numpy as np
from PIL import Image
from .engine import sha256
from .training_store import validate_box
EXT={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}
MAX_BYTES=80*1024*1024
MAX_PIXELS=65_000_000
DATE_SUFFIX=re.compile(r'\s+(?:\d{8}|\d{1,2}[-_]\d{1,2}[-_]\d{2,4})$')
def normalized_name(s):
    return ' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())
def source_hint(name):
    p=PurePosixPath(str(name).replace('\\','/'));stem=p.stem
    # Original OCR tool: <PDF name>_page_11_notice_2.png.
    m=re.fullmatch(r'(.+)_page_(\d+)_(?:notice|ad|manual|historical)_[\w-]+',stem,re.I)
    if m:return normalized_name(m[1]),int(m[2])
    # Published output from this tool: <PDF name>_<path hash>/page_0011_ad_002.png.
    m=re.fullmatch(r'page_(\d+)_(?:notice|ad|manual|historical)_[\w-]+',stem,re.I)
    if m and p.parent.name:
        par=re.sub(r'_[0-9a-f]{6}$','',p.parent.name,flags=re.I)
        return normalized_name(par),int(m[1])
    return None
def resolve(name,docs):
    hint=source_hint(name)
    if not hint:return None,'Unrecognized filename (need PDF name and page number)'
    stem,pg=hint
    exact=[d for d in docs if normalized_name(Path(d['pdf']).stem)==stem]
    # Only permit a unique omitted date, never guess a different date or edition.
    if not exact:
        base=DATE_SUFFIX.sub('',stem)
        if base!=stem:exact=[d for d in docs if normalized_name(Path(d['pdf']).stem)==base]
    if len(exact)!=1:return None,'Source PDF missing or filename ambiguous'
    if not 1<=pg<=int(exact[0]['pages']):return None,'Page number outside source PDF'
    return (exact[0],pg),None
def image_bytes(stream):
    # Sized read prevents a huge uncompressed ZIP member from exhausting memory.
    b=stream.read(MAX_BYTES+1)
    if len(b)>MAX_BYTES:raise ValueError('Crop exceeds 80 MB limit')
    with Image.open(io.BytesIO(b)) as im:
        w,h=im.size
        if w*h>MAX_PIXELS or min(w,h)<8:raise ValueError('Crop dimensions unsupported or too small')
        im=im.convert('L')
        im.thumbnail((2100,2100),Image.Resampling.LANCZOS)
        return np.asarray(im),w,h
def page_pixels(page,long=1850):
    z=long/max(page.rect.width,page.rect.height)
    p=page.get_pixmap(matrix=fitz.Matrix(z,z),colorspace=fitz.csGRAY,alpha=False)
    return np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width)
def locate(page,bitmap,orig_width,orig_height,physical_width,physical_height):
    """Coarse exact-scale template registration with uniqueness check.
    Legacy images were saved at 300 DPI. Other common DPI values are fallback.
    """
    H,W=page.shape;best=None
    if np.std(bitmap)<5:return None
    # Fixed size rather than unrestricted multiscale search avoids spurious
    # similarity matches and is fast even on an ordinary CPU.
    for dpi in (300,200,150,250,400,96,600):
        v=[]
        for delta in ((1.,.995,1.005,.99,1.01) if dpi==300 else (1.,)):
            w=round(orig_width*W/(physical_width*dpi/72)*delta)
            h=round(orig_height*H/(physical_height*dpi/72)*delta)
            if min(w,h)<14 or w>W or h>H or (w,h) in v:continue
            v.append((w,h))
            t=cv2.resize(bitmap,(w,h),interpolation=cv2.INTER_AREA if w<bitmap.shape[1] else cv2.INTER_LINEAR)
            if np.std(t)<5:continue
            r=cv2.matchTemplate(page,t,cv2.TM_CCOEFF_NORMED)
            _,s,_,(x,y)=cv2.minMaxLoc(r)
            if not math.isfinite(s) or (best and s<=best['score']):continue
            # Reject near-tied peaks outside the immediate localization basin.
            mx=max(6,w//6);my=max(6,h//6)
            r[max(0,y-my):y+my+1,max(0,x-mx):x+mx+1]=-1
            margin=s-cv2.minMaxLoc(r)[1]
            # Independent consistency across crop quadrants; blank patches do
            # not supply evidence. Avoid a high score driven by just one logo.
            actual=page[y:y+h,x:x+w];parts=[]
            for yy in range(2):
                for xx in range(2):
                    a=actual[yy*h//2:(yy+1)*h//2,xx*w//2:(xx+1)*w//2].astype(np.float32)
                    b=t[yy*h//2:(yy+1)*h//2,xx*w//2:(xx+1)*w//2].astype(np.float32)
                    if min(a.std(),b.std())>=5:
                        a-=a.mean();b-=b.mean();parts.append(float((a*b).mean()/(a.std()*b.std())))
            best={'box':[x/W,y/H,w/W,h/H],'score':float(s),'margin':float(margin),'dpi':dpi,'patch_score':float(np.median(parts)) if parts else 0.,'patches':len(parts)}
            if s>=.94 and margin>=.10 and best['patch_score']>=.75:break
        if best and best['score']>=.84 and best['margin']>=.12 and best['patch_score']>=.66:break
        # A credible 300-DPI match needs no slow fallback scale sweep.
        if dpi==300 and best and best['score']>=.73 and best['margin']>=.16 and best['patch_score']>=.57:break
    if not best:return None
    # These are location-matching gates, not probability or ad-quality scores.
    threshold=.73 if best['dpi']==300 else .84
    if best['score']<threshold or best['margin']<.10 or best['patch_score']<.57 or best['patches']<2:return None
    best['box']=validate_box(best['box'])
    return best

def match_archive(source,docs,progress=lambda d:None,stop=lambda:False):
    """Match one ZIP or folder against exact filenames in the currently loaded batch."""
    cv2.setNumThreads(1)
    start=time.perf_counter();source=Path(source).expanduser().resolve()
    if not source.exists():raise ValueError('Historical crop archive/folder not found')
    rejected=[];groups=defaultdict(list);matches=[];matched_docs=set();known={}
    def run(items,opener):
        total=len(items);done=0
        for name,item in items:
            res,reason=resolve(name,docs)
            if reason:rejected.append({'image':name,'reason':reason});done+=1
            else:
                doc,pg=res;groups[(doc['pdf'],pg)].append((name,item));known[doc['pdf']]=doc
        progress(dict(done=done,total=total,matched=0,message='Matched filenames; comparing image content'))
        for pdf,pg in groups:
            if stop():break
            doc=known[pdf];items=groups[(pdf,pg)]
            try:
                if pdf not in matched_docs:
                    if sha256(pdf)!=doc['sha256']:raise ValueError('Source PDF has changed since processing')
                    matched_docs.add(pdf)
                with fitz.open(pdf) as d:
                    p=d[pg-1];im=page_pixels(p)
                    for name,item in items:
                        if stop():break
                        try:
                            with opener(item) as f:bm,w,h=image_bytes(f)
                            result=locate(im,bm,w,h,p.rect.width,p.rect.height)
                            if result:
                                matches.append({'pdf':Path(pdf).name,'sha256':doc['sha256'],'page':pg,'image':name,**result})
                            else:rejected.append({'image':name,'reason':'No unique high-enough visual match'})
                        except Exception as e:rejected.append({'image':name,'reason':str(e)})
                        done+=1;progress(dict(done=done,total=total,matched=len(matches),message=f'{Path(pdf).name} · page {pg}'))
            except Exception as e:
                for name,_ in items:rejected.append({'image':name,'reason':str(e)});done+=1
        return total,done
    if source.is_dir():
        items=[(str(p.relative_to(source)).replace('\\','/'),p) for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXT]
        total,done=run(items,lambda p:p.open('rb'))
    elif source.suffix.lower()=='.zip':
        with zipfile.ZipFile(source) as z:
            # Direct read only; no extraction and no trust in member paths.
            items=[(x.filename,x) for x in z.infolist() if not x.is_dir() and PurePosixPath(x.filename).suffix.lower() in EXT]
            total,done=run(items,z.open)
    else:raise ValueError('Choose a ZIP of old ad images or an extracted folder')
    return {'format':'VM AdExtract historical visual matches v1','total':total,'completed':done,'cancelled':bool(stop()),'matched':len(matches),'matches':matches,'unmatched':rejected,'elapsed_seconds':round(time.perf_counter()-start,2)}
