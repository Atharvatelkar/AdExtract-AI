"""Integrate visually matched historical crops into the existing review workspace.
Historical-only additions are pending and are NOT included in public output
unless the human explicitly accepts them.
"""
from collections import defaultdict
from pathlib import Path
import json,hashlib
import fitz
from .engine import atomic_json,write_csv,sha256,crop_pdf
from .regions import Box
from .training_store import validate_box,overlap
FIELDS=['pdf','page','file','path','width','height','score','source','review','duplicate_of','sha256','box_pdf','box_normalized']
def read_json(path,default):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default
def metadata(root):
    return read_json(Path(root)/'historical_matches.json',{})
def read_box(r):
    b=r['box_normalized']
    return json.loads(b) if isinstance(b,str) else b
def crop_row(doc,pg,box,score,root):
    folder=Path(doc['folder']);file=Path(doc['pdf'])
    if not folder.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Invalid workspace source folder')
    sig=hashlib.sha256(json.dumps([pg,[round(x,5) for x in box]]).encode()).hexdigest()[:12]
    filename=f'page_{pg:04d}_historical_{sig}.png';p=folder/filename
    with fitz.open(file) as d:
        page=d[pg-1];H=1850;W=round(page.rect.width/page.rect.height*H)
        x,y,w,h=box;b=Box(round(x*W),round(y*H),max(1,round(w*W)),max(1,round(h*H)),score,'historical')
        clip,wpx,hpx=crop_pdf(page,b,(H,W),p,300,3600)
    return dict(pdf=str(file),page=pg,file=filename,path=str(p),width=wpx,height=hpx,score=score,source='historical',review='pending',duplicate_of='',sha256=sha256(p),box_pdf=clip,box_normalized=box)
def apply_matches(root,docs,records,report,processed,checks):
    root=Path(root); refs=metadata(root);manual=read_json(root/'manual_crops.json',[])
    by_page=defaultdict(list)
    for r in records:by_page[(r['pdf'],int(r['page']))].append(r)
    summary=dict(added=0,linked=0,already_linked=0,skipped_reviewed=0,unavailable=0,failed=0,matched_pages=0)
    failures=[];verified={};pages=set();new=[]
    for m in report.get('matches',[]):
        try:
            digest=m['sha256'];pg=int(m['page']);box=validate_box(m['box'])
            exact=[d for d in docs if d['sha256']==digest and Path(d['pdf']).name==m['pdf']]
            if not exact:exact=[d for d in docs if d['sha256']==digest]
            if len(exact)!=1 or not 1<=pg<=int(exact[0]['pages']):summary['unavailable']+=1;continue
            doc=exact[0];key=(doc['pdf'],pg)
            if checks.get(doc['folder']+':'+str(pg)):summary['skipped_reviewed']+=1;continue
            if not processed(doc,pg):summary['unavailable']+=1;continue
            if doc['pdf'] not in verified:verified[doc['pdf']]=sha256(doc['pdf'])==digest
            if not verified[doc['pdf']]:raise ValueError('Source PDF changed after matching')
            score=float(m['score'])
            if not .73<=score<=1.:raise ValueError('Invalid match score')
            # Preserve human decisions; never accept or revive a rejected box.
            existing=[(overlap(box,read_box(r)),r) for r in by_page[key]]
            best=max(existing,key=lambda x:x[0],default=(0,None))
            if best[0]>=.88:
                row=best[1];kind='already_linked' if row['path'] in refs else 'linked'
            else:
                row=crop_row(doc,pg,box,score,root)
                # Stable filenames and overlap protection make imports idempotent.
                if any(r['path']==row['path'] for r in by_page[key]):
                    row=next(r for r in by_page[key] if r['path']==row['path']);kind='already_linked'
                else:
                    new.append(row);manual.append(row);by_page[key].append(row);kind='added'
            refs[row['path']]={'image':str(m['image']),'score':score,'box':box,'margin':float(m.get('margin',0)),'dpi':m.get('dpi',300),'review_hint':m.get('review_hint','')}
            summary[kind]+=1;pages.add(key)
        except Exception as e:
            summary['failed']+=1;failures.append({'image':str(m.get('image','')),'reason':str(e)})
    # Retain manual decisions/records across resumptions; no public publication here.
    if new:
        atomic_json(root/'manual_crops.json',manual)
        write_csv(root/'advertisements.csv',records+new,FIELDS)
    atomic_json(root/'historical_matches.json',refs)
    summary['matched_pages']=len(pages)
    summary['failures']=failures
    return summary,new
