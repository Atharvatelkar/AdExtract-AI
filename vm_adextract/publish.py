"""Separate internal processing storage from the user's image-only output."""
from pathlib import Path
import json,os,shutil,hashlib
def workspace(output):
    output=Path(output).expanduser().resolve()
    # Windows application data keeps metadata out of the user's document area.
    # Linux/macOS use a separate sibling for transparent local development.
    if os.name=='nt' and os.environ.get('LOCALAPPDATA'):
        key=hashlib.sha256(str(output).casefold().encode()).hexdigest()[:20]
        return Path(os.environ['LOCALAPPDATA'])/'VM AdExtract'/'workspaces-v7'/key
    return output.parent/('.'+output.name+'.vmadextract-v7')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def manifest(output):
    try:return json.loads((workspace(output)/'published.json').read_text(encoding='utf-8'))
    except Exception:return {}
def save(output,m):
    p=workspace(output)/'published.json';p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def valid_dest(output,p):
    root=Path(output).resolve();p=Path(p)
    return p.resolve().is_relative_to(root) and p.suffix.lower()=='.png'
def remove(output,item):
    p=Path(item['path'])
    if valid_dest(output,p) and p.is_file() and digest(p)==item['sha256']:
        p.unlink()
        try:p.parent.rmdir()
        except OSError:pass
def destination(output,row,m):
    from .engine import safe_name
    source=Path(row['path']);name=safe_name(Path(row['pdf']).stem)
    identifier=hashlib.sha256(row['pdf'].encode()).hexdigest()[:6]
    base=Path(output).resolve()/(name+'_'+identifier)/source.name
    # An unrelated pre-existing image is never overwritten.
    base.parent.mkdir(parents=True,exist_ok=True)
    dest=base;count=2
    while dest.exists():
        if any(v['path']==str(dest) and digest(dest)==v['sha256'] for v in m.values()):break
        dest=base.with_name(f'{base.stem}_{count}{base.suffix}');count+=1
    return dest
def publishable(row):
    return row.get('review')!='rejected' and (row.get('source')!='historical' or row.get('review')=='accepted')
def sync(output,records,prune=True):
    # The chosen folder is always a PNG-only delivery for software-generated files.
    # Existing unrelated user files are preserved.
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    m=manifest(output);wanted={r['path']:r for r in records if publishable(r)}
    for k,v in list(m.items()):
        if prune and k not in wanted:remove(output,v);m.pop(k,None)
    for key,r in wanted.items():
        src=Path(key)
        if not src.is_file():continue
        old=m.get(key);dest=Path(old['path']) if old else destination(output,r,m)
        if not valid_dest(output,dest):raise ValueError('Invalid publish destination')
        if old and dest.exists() and digest(dest)!=old['sha256']:
            dest=destination(output,r,{k:v for k,v in m.items() if k!=key})
        if not dest.exists() or digest(dest)!=r['sha256']:
            tmp=dest.with_suffix('.tmp');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,tmp);os.replace(tmp,dest)
        m[key]={'path':str(dest),'sha256':r['sha256']}
    save(output,m)
    return len(m)
def sync_many(output,rows):
    m=manifest(output)
    for row in rows:
        key=row['path']
        if not publishable(row):
            old=m.pop(key,None)
            if old:remove(output,old)
        else:
            old=m.get(key);dest=Path(old['path']) if old else destination(output,row,m)
            if not valid_dest(output,dest):raise ValueError('Invalid publish destination')
            if old and dest.exists() and digest(dest)!=old['sha256']:dest=destination(output,row,{k:v for k,v in m.items() if k!=key})
            if not dest.exists() or digest(dest)!=row['sha256']:
                tmp=dest.with_suffix('.tmp');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(key,tmp);os.replace(tmp,dest)
            m[key]={'path':str(dest),'sha256':row['sha256']}
    save(output,m)
    return len(m)
def sync_one(output,row):return sync_many(output,[row])
