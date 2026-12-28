"""Cumulative, local-only training label corpus. No network calls."""
from pathlib import Path
from collections import Counter
import json,os,math,time
from .locks import FileLock
ROOT=Path(__file__).resolve().parents[1]
def root():
    # Portable, private corpus travels with the extracted application folder.
    # Tests can redirect it to an isolated temporary directory.
    return Path(os.environ.get('VM_ADEXTRACT_TRAINING_DIR',str(ROOT/'models'/'private_training'))).expanduser().resolve()
def lock_path():return root()/'app.lock'
def read():
    p=root()/'corpus.json'
    if not p.exists():return {}
    d=json.loads(p.read_text(encoding='utf-8'))
    if d.get('format')!='VM AdExtract private corpus v2':raise ValueError('Unrecognized training corpus. Existing data was not changed.')
    rows=d.get('pages',[])
    return {(str(r['sha256']),int(r['page'])):r for r in rows}
def validate_box(box):
    if len(box)!=4:raise ValueError('Invalid training rectangle')
    x,y,w,h=map(float,box)
    if not all(map(math.isfinite,(x,y,w,h))) or not (0<=x<1 and 0<=y<1 and 0<w<=1-x+1e-4 and 0<h<=1-y+1e-4):
        raise ValueError('Invalid training rectangle. Recheck the original page.')
    return [x,y,min(w,1-x),min(h,1-y)]
def overlap(a,b):
    x,y,w,h=a;X,Y,W,H=b
    i=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return i/max(1e-9,w*h+W*H-i)
def clean_rows(rows):
    seen={};duplicates=0
    for row in rows:
        sha=str(row['sha256']);pg=int(row['page']);key=(sha,pg)
        if len(sha)!=64 or not all(c in '0123456789abcdef' for c in sha) or pg<1:raise ValueError('Invalid source identity')
        path=str(Path(row['source_path']).resolve())
        ads=[validate_box(b) for b in row.get('ads',[])]
        # A duplicate annotation would create a contradictory training target.
        for i,a in enumerate(ads):
            if any(overlap(a,b)>.8 for b in ads[:i]):raise ValueError(f'Duplicate accepted ad on {Path(path).name}, page {pg}. Reject the extra box and save again.')
        rej=[validate_box(b) for b in row.get('rejected',[])]
        data={'sha256':sha,'page':pg,'source_path':path,'pdf':Path(path).name,'ads':ads,'rejected':rej}
        if key in seen:
            prev=seen[key]['ads']
            if len(prev)!=len(ads) or any(not any(overlap(a,b)>.75 for b in prev) for a in ads):
                raise ValueError(f'Conflicting reviewed exact-duplicate PDF pages: {Path(path).name}, page {pg}. Check duplicates before saving.')
            duplicates+=1
        seen[key]=data
    return seen,duplicates
def write(rows):
    from .engine import atomic_json
    r=root();r.mkdir(parents=True,exist_ok=True)
    atomic_json(r/'corpus.json',{'format':'VM AdExtract private corpus v2','updated':time.time(),'pages':list(rows.values())})
def add(rows,scope=()):
    # Update only the current reviewed pages. If a page has been reopened and
    # no longer fully reviewed, remove its previously saved snapshot from this batch.
    new,duplicates=clean_rows(rows)
    with FileLock(root()/'corpus.lock'):
        current=read()
        for k in scope:
            if k not in new:current.pop(k,None)
        current.update(new);write(current)
    return {**stats(current),'added':len(new),'duplicate_pages':duplicates}
def invalidate(key):
    with FileLock(root()/'corpus.lock'):
        rows=read()
        if key in rows:
            rows.pop(key);write(rows)
def stats(rows=None):
    rows=read() if rows is None else rows;v=list(rows.values())
    return {'pages':len(v),'pdfs':len({r['sha256'] for r in v}),'ads':sum(len(r['ads']) for r in v),'negative_pages':sum(not r['ads'] for r in v)}
def source_pages():
    """Verify every unique source once. Do not silently drop missing/changing input."""
    from .engine import sha256
    data=read();checked=set();out=[]
    for r in data.values():
        p=Path(r['source_path']);digest=r['sha256'];key=(str(p),digest)
        if key not in checked:
            if not p.is_file():raise ValueError(f'Training source missing: {p}. Restore the original PDF or re-save its reviewed pages from the new location.')
            if sha256(p)!=digest:raise ValueError(f'Training source changed: {p}. Restore the original PDF, or review the new content separately.')
            checked.add(key)
        out.append({'id':len(out),'doc':digest,'pdf':str(p),'page':r['page'],'ads':r['ads'],'rejected':r.get('rejected',[]),'ignore':[],'split':'train'})
    return out
