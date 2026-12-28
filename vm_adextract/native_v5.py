"""Optional native PDF structure. Scanned pages return empty structure; no OCR."""
import re
import numpy as np
PAT=re.compile(r'\b(?:tender|e[- ]?tender|advertisement|public notice|notice inviting|recruitment|classifieds?|auction|corrigendum|invitation for bids|name change|property for sale|vacanc(?:y|ies)|admission|obituary|lost and found)\b|निविदा|टेंडर|विज्ञापन|प्रवेश सूचना|आम सूचना|सार्वजनिक सूचना|नीलामी|शोक संदेश|नाम परिवर्तन|जाहीरात|जाहीर सूचना|जाहिरात|हरवले|भरती|रिक्त पद|आवश्यकता',re.I)
def extract(page):
    try:
        if page.rotation!=0:return {}
        W,H=page.rect.width,page.rect.height
        region=[]; maps=np.zeros((3,128,90),np.float32)
        def box(rect):
            x,y,r,b=rect
            return max(0,x/W),max(0,y/H),min(1,r/W),min(1,b/H)
        def paint(m,x,y,r,b,v=1):
            if r>x and b>y:m[int(y*128):min(128,int(np.ceil(b*128))),int(x*90):min(90,int(np.ceil(r*90)))]=v
        # Native span text can help distinguish notices without OCR. Ignore single full-page image.
        import fitz
        d=page.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
        for block in d.get('blocks',[]):
            if block.get('type')!=0:continue
            txt=' '.join(s.get('text','') for ln in block.get('lines',[]) for s in ln.get('spans',[]))
            if not txt.strip():continue
            x,y,r,b=box(block['bbox'])
            paint(maps[0],x,y,r,b)
            if PAT.search(txt):paint(maps[1],x,y,r,b)
            for line in block.get('lines',[]):
                for span in line.get('spans',[]):
                    if PAT.search(span.get('text','')):
                        a,c,z,e=box(span['bbox']);paint(maps[2],a,c,z,e)
        infos=page.get_image_info()
        for info in infos:
            x,y,r,b=box(info['bbox'])
            if .001<(r-x)*(b-y)<.94:region.append((x,y,r-x,b-y))
        # Closed vector paths may contain exact notice rectangles.
        if maps[0].any():
            for dr in page.get_drawings():
                for item in dr.get('items',[]):
                    if item[0]=='re':
                        x,y,r,b=box(item[1])
                        if .001<(r-x)*(b-y)<.95 and (r-x)>.018 and (b-y)>.009:region.append((x,y,r-x,b-y))
        raster_long=None
        # Only use original-scan resolution for an unrotated full-page raster
        # with no text, vector overlay, annotations or masks. Otherwise render crops.
        if not maps[0].any() and len(infos)==1 and page.rotation==0 and page.first_annot is None:
            inf=infos[0];x,y,r,b=box(inf['bbox']);tr=inf['transform']
            if x<.002 and y<.002 and r>.998 and b>.998 and tr[0]>0 and tr[3]>0 and abs(tr[1])+abs(tr[2])<.001:
                drawings=page.get_drawings()
                if not drawings and 300<=max(inf['width'],inf['height'])<=6000:
                    raster_long=max(inf['width'],inf['height'])
        return {'regions':region,'maps':list(maps),'raster_long':raster_long}
    except Exception:return {}
