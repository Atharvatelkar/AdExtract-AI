"""Bounded, resumable PDF processing; the GUI and CLI use the same engine."""
from __future__ import annotations
import concurrent.futures as cf
from concurrent.futures.process import BrokenProcessPool
import csv, hashlib, json, os, re, time, zipfile, shutil
from dataclasses import asdict, dataclass
from pathlib import Path
import multiprocessing as mp
import threading
import traceback
import cv2
import fitz
import numpy as np
from .detect import Detector
from .native_v5 import extract
from .locks import FileLock

VERSION="7.0.0"
ROOT=Path(__file__).resolve().parents[1]
BASE_MODEL=ROOT/"models"/"ad_quality_v5.txt"
_private=ROOT/"models"/"private"
DEFAULT_MODEL=(_private/"ad_quality_v5.txt" if all((_private/f).is_file() for f in ("ad_quality_v5.txt","ad_classifier_v5.txt","ad_gate_v5.txt","ad_v5_config.json")) else BASE_MODEL)

@dataclass(frozen=True)
class Settings:
    mode: str="Deep"
    device: str="Auto"
    workers: int=0
    model: str=str(DEFAULT_MODEL)
    max_crop_pixels: int=3600
    dpi: int=300
    resume: bool=True
    def signature(self):
        p=Path(self.model) if self.model else None
        model_hash=sha256(p) if p and p.is_file() else "layout"
        extra_models=sorted(p.parent.glob("ad_*_v5.txt"))+[p.parent/"ad_v5_config.json"] if p else []
        model_hash+="".join(sha256(q) for q in extra_models if q.is_file())
        return hashlib.sha256(json.dumps([VERSION,self.mode,self.dpi,self.max_crop_pixels,model_hash]).encode()).hexdigest()[:12]

def worker_capacity():
    # Use conservative memory-aware defaults; user can choose fewer workers.
    available=None
    try:
        if os.name=="nt":
            import ctypes
            class Status(ctypes.Structure):
                _fields_=[("length",ctypes.c_ulong),("memory_load",ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ("total_physical","available_physical","total_page","available_page","total_virtual","available_virtual","extended")]
            st=Status();st.length=ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):available=st.available_physical
        else:available=os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
    except Exception:pass
    memory_workers=max(1,int((available or 6*1024**3)/(950*1024**2)))
    return max(1,min(8,os.cpu_count() or 2,memory_workers))
def cpu_workers():return max(1,min(4,(os.cpu_count() or 2)//2,worker_capacity()))
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def safe_name(s):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',s).strip(" .")[:90] or "newspaper"
def atomic_json(p,data):
    p=Path(p); tmp=p.with_suffix(p.suffix+".tmp"); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8"); os.replace(tmp,p)
def scan_inputs(paths):
    files=[]
    for p in map(Path,paths):
        if p.is_dir(): files.extend(x for x in p.rglob("*") if x.is_file() and x.suffix.lower()==".pdf")
        elif p.is_file() and p.suffix.lower()==".pdf": files.append(p)
    return sorted(set(p.resolve() for p in files),key=str)

_DET=None
_DOC=None
_DOC_PATH=None
def init_worker(settings):
    global _DET
    cv2.setNumThreads(1)
    _DET=Detector(settings.model,settings.device,threads=1,mode=settings.mode)
def get_doc(path):
    global _DOC,_DOC_PATH
    if _DOC_PATH!=path:
        if _DOC is not None: _DOC.close()
        _DOC=fitz.open(path);_DOC_PATH=path
    return _DOC

def render(page, long_edge):
    # Scale to pixels, not fixed DPI; newspaper PDFs have wildly variable physical page sizes.
    matrix=fitz.Matrix(long_edge/max(page.rect.width,page.rect.height),long_edge/max(page.rect.width,page.rect.height))
    pix=page.get_pixmap(matrix=matrix,colorspace=fitz.csRGB,alpha=False)
    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
    return rgb

def crop_bounds(page,b,rgb_shape):
    H,W=rgb_shape[:2];r=page.rect;sx=r.width/W;sy=r.height/H
    pad=max(1,round(min(b.w,b.h)*.008))
    clip=fitz.Rect(r.x0+max(0,b.x-pad)*sx,r.y0+max(0,b.y-pad)*sy,
                   r.x0+min(W,b.x+b.w+pad)*sx,r.y0+min(H,b.y+b.h+pad)*sy)&r
    return clip,sx,sy

def png_write(out,rgb):
    # Fast lossless compression, identical decoded pixels. No quality loss.
    tmp=out.with_suffix(".tmp.png")
    ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:raise RuntimeError('PNG encoding failed')
    tmp.write_bytes(buf.tobytes());os.replace(tmp,out)

def crop_pdf(page,b,rgb_shape,out,dpi,max_crop,native_rgb=None):
    clip,sx,sy=crop_bounds(page,b,rgb_shape)
    if clip.is_empty:return None
    if native_rgb is not None:
        # Render the original full-page scanned image exactly once at its native
        # resolution, then crop in native pixel space. No redundant upscaling.
        r=page.rect;H,W=native_rgb.shape[:2]
        x=max(0,int(np.floor((clip.x0-r.x0)*W/r.width)));y=max(0,int(np.floor((clip.y0-r.y0)*H/r.height)))
        X=min(W,int(np.ceil((clip.x1-r.x0)*W/r.width)));Y=min(H,int(np.ceil((clip.y1-r.y0)*H/r.height)))
        crop=native_rgb[y:Y,x:X]
        if not crop.size:return None
        h,w=crop.shape[:2]
        if max(h,w)>max_crop:
            s=max_crop/max(h,w);crop=cv2.resize(crop,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_AREA)
        png_write(out,crop);return [round(x,4) for x in clip],crop.shape[1],crop.shape[0]
    z=min(dpi/72,max_crop/max(clip.width,clip.height))
    z=min(max_crop/max(clip.width,clip.height),max(z,1/max(sx,sy)))
    pix=page.get_pixmap(matrix=fitz.Matrix(z,z),clip=clip,colorspace=fitz.csRGB,alpha=False)
    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
    png_write(out,rgb)
    return [round(x,4) for x in clip],pix.width,pix.height

def page_task(task):
    path,index,folder,settings=task
    started=time.perf_counter()
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/f"page_{index+1:04d}.json"
    if settings.resume and manifest.is_file():
        try:
            cached=json.loads(manifest.read_text(encoding="utf-8"))
            if cached.get("pdf")==path and cached.get("page")==index+1 and all((folder/x["file"]).is_file() and sha256(folder/x["file"])==x["sha256"] for x in cached["ads"]):
                cached["cached"]=True;return cached
        except Exception: pass
    if manifest.exists():manifest.unlink()
    page=get_doc(path)[index]
    rgb=render(page,{"Fast":1150,"Balanced":1500,"Deep":1700}[settings.mode])
    native=extract(page)
    boxes=_DET.predict(rgb,settings.mode,native)
    native_rgb=None
    if boxes and native.get('raster_long'):
        native_rgb=render(page,native['raster_long'])
    ads=[]
    for no,b in enumerate(boxes,1):
        fn=f"page_{index+1:04d}_ad_{no:03d}.png"; out=folder/fn
        item=crop_pdf(page,b,rgb.shape,out,settings.dpi,settings.max_crop_pixels,native_rgb=native_rgb)
        if item is None: continue
        clip,w,h=item
        ads.append({"file":fn,"page":index+1,"box_pdf":clip,"box_normalized":[round(b.x/rgb.shape[1],6),round(b.y/rgb.shape[0],6),round(b.w/rgb.shape[1],6),round(b.h/rgb.shape[0],6)],
                    "width":w,"height":h,"score":round(b.score,4),"source":b.source,"review":"pending","sha256":sha256(out)})
    active={a["file"] for a in ads}
    for stale in folder.glob(f"page_{index+1:04d}_ad_*.png"):
        if stale.name not in active: stale.unlink()
    result={"pdf":path,"page":index+1,"ads":ads,"seconds":round(time.perf_counter()-started,3),"cached":False,"backend":_DET.backend,"note":_DET.note}
    atomic_json(manifest,result)
    return result

class Control:
    def __init__(self): self.paused=threading.Event();self.cancelled=threading.Event()
    def pause(self): self.paused.set()
    def resume(self): self.paused.clear()
    def cancel(self): self.cancelled.set();self.paused.clear()

def write_csv(path,rows,fields):
    temp=Path(str(path)+".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)

def _run_batch(paths,output,settings=Settings(),progress=lambda *args:None,control=None):
    control=control or Control(); output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter(); files=scan_inputs(paths); errors=[]; records=[]; duplicates={}; tasks=[]; documents=[]; page_log=[]; alias_tasks=[]; canonical_folders={}
    signature=settings.signature()
    progress({"type":"status","message":"Checking PDFs and creating job list..."})
    for file in files:
        if control.cancelled.is_set(): break
        try:
            digest=sha256(file)
            with fitz.open(file) as d:
                if d.needs_pass: raise ValueError("Password-protected PDF")
                pages=len(d)
            folder=output/f"{safe_name(file.stem)}_{hashlib.sha256(str(file).encode()).hexdigest()[:6]}_{digest[:6]}_{signature}"
            folder.mkdir(exist_ok=True)
            alias=duplicates.get(digest,"")
            duplicates.setdefault(digest,str(file))
            documents.append({"pdf":str(file),"pages":pages,"sha256":digest,"duplicate_of":alias,"folder":str(folder)})
            if alias:
                alias_tasks.extend((str(file),i,str(folder),canonical_folders[digest]) for i in range(pages))
            else:
                canonical_folders[digest]=str(folder)
                tasks.extend((str(file),i,str(folder),settings) for i in range(pages))
        except Exception as e:errors.append({"pdf":str(file),"page":0,"error":str(e)})
    total=len(tasks)+len(alias_tasks); work_total=len(tasks); done=0; cached=0; reused=0; count=0; backend="";note=""
    # Only one model session for GPU to avoid VRAM pressure. CPU jobs use multiple processes.
    probe=Detector(settings.model,settings.device,threads=1,mode=settings.mode);gpu=probe.session is not None or bool(getattr(probe,"accelerated",False))
    backend=probe.backend;note=probe.note;del probe
    workers=max(1,min(2 if gpu else 8,worker_capacity(),settings.workers or cpu_workers()))
    progress({"type":"start","total":total,"files":len(files),"workers":workers,"backend":backend,"note":note})
    # Process bounded number of pages concurrently. Pause/cancel stop new submissions.
    if work_total:
        ctx=mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(settings,),mp_context=ctx) as pool:
            pending={};idx=0;broken=False
            while pending or (idx<work_total and not control.cancelled.is_set() and not broken):
                if not control.paused.is_set() and not control.cancelled.is_set() and not broken:
                    while idx<work_total and len(pending)<workers*2:
                        task=tasks[idx]
                        try:pending[pool.submit(page_task,task)]=task;idx+=1
                        except (BrokenProcessPool,OSError) as e:
                            errors.append({"pdf":task[0],"page":task[1]+1,"error":"Worker pool stopped; retry with fewer workers: "+str(e)})
                            broken=True;break
                if not pending:
                    time.sleep(.15);continue
                completed,_=cf.wait(pending,timeout=.25,return_when=cf.FIRST_COMPLETED)
                for f in completed:
                    task=pending.pop(f); path,i,folder,_=task
                    try:
                        result=f.result();cached+=bool(result.get("cached"));backend=result["backend"];note=result["note"]
                        for ad in result["ads"]:records.append({"pdf":path,**ad,"path":str(Path(folder)/ad["file"])})
                        count+=len(result["ads"])
                        page_log.append({"pdf":path,"page":i+1,"status":"processed","candidates":len(result["ads"]),"seconds":result.get("seconds",0),"cached":bool(result.get("cached"))})
                    except Exception as e:
                        if isinstance(e,BrokenProcessPool):broken=True
                        errors.append({"pdf":path,"page":i+1,"error":str(e)});page_log.append({"pdf":path,"page":i+1,"status":"error","candidates":0,"seconds":0,"cached":False})
                    done+=1
                    progress({"type":"progress","done":done,"total":total,"ads":count,"errors":len(errors),"cached":cached,"elapsed":time.perf_counter()-start,"file":Path(path).name,"page":i+1,"backend":backend})
    # Exact duplicate PDFs: share the immutable image bytes, preserve every distinct
    # publication occurrence, independent review states and the source filename.
    for path,i,folder,canonical in alias_tasks:
        if control.cancelled.is_set():break
        while control.paused.is_set() and not control.cancelled.is_set():time.sleep(.15)
        if control.cancelled.is_set():break
        target=Path(folder); src=Path(canonical);target.mkdir(exist_ok=True)
        try:
            result=json.loads((src/f"page_{i+1:04d}.json").read_text(encoding="utf-8"))
            for ad in result["ads"]:
                a=src/ad["file"]; b=target/ad["file"]
                if not b.exists() or sha256(b)!=ad["sha256"]:
                    tmp=b.with_suffix(".copy.tmp")
                    if tmp.exists():tmp.unlink()
                    try:os.link(a,tmp)
                    except OSError:shutil.copy2(a,tmp)
                    os.replace(tmp,b)
                records.append({"pdf":path,**ad,"path":str(b)})
            result["pdf"]=path;result["reused"]=True;atomic_json(target/f"page_{i+1:04d}.json",result)
            reused+=1;count+=len(result["ads"])
            page_log.append({"pdf":path,"page":i+1,"status":"processed","candidates":len(result["ads"]),"seconds":0,"cached":True})
        except Exception as e:
            errors.append({"pdf":path,"page":i+1,"error":"Duplicate source: "+str(e)})
            page_log.append({"pdf":path,"page":i+1,"status":"error","candidates":0,"seconds":0,"cached":False})
        done+=1
        progress({"type":"progress","done":done,"total":total,"ads":count,"errors":len(errors),"cached":cached,"reused":reused,"elapsed":time.perf_counter()-start,"file":Path(path).name,"page":i+1,"backend":backend})
    # Merge separately reviewed manual crops without re-running detection.
    try:
        manual=json.loads((output/"manual_crops.json").read_text(encoding="utf-8"))
        active_folders={str(Path(d["folder"])) for d in documents}
        records.extend(r for r in manual if str(Path(r["path"]).parent) in active_folders and Path(r["path"]).is_file())
    except Exception: pass
    # Duplicate crops are retained to preserve every publication occurrence.
    seen={}
    reviews_path=output/"reviews.json"
    try: reviews=json.loads(reviews_path.read_text(encoding="utf-8"))
    except Exception: reviews={}
    for r in records:
        r["duplicate_of"]=seen.get(r["sha256"],"")
        seen.setdefault(r["sha256"],r["path"])
        r["review"]=reviews.get(r["path"],r.get("review","pending"))
    records.sort(key=lambda r:(r["pdf"],r["page"],r["file"]))
    write_csv(output/"advertisements.csv",records,["pdf","page","file","path","width","height","score","source","review","duplicate_of","sha256","box_pdf","box_normalized"])
    write_csv(output/"errors.csv",errors,["pdf","page","error"])
    logged={(r["pdf"],r["page"]) for r in page_log}
    for d in documents:
        for pg in range(1,d["pages"]+1):
            if (d["pdf"],pg) not in logged:page_log.append({"pdf":d["pdf"],"page":pg,"status":"not processed","candidates":0,"seconds":0,"cached":False})
    write_csv(output/"pages.csv",sorted(page_log,key=lambda r:(r["pdf"],r["page"])),["pdf","page","status","candidates","seconds","cached"])
    success=sum(r["status"]=="processed" for r in page_log)
    failed=sum(r["status"]=="error" for r in page_log)
    summary={"successful_pages":success,"failed_pages":failed,"unprocessed_pages":total-success-failed,"version":VERSION,"files":len(files),"pages":total,"completed":done,"ads":len(records),"cached_pages":cached,"reused_duplicate_pages":reused,"errors":len(errors),"elapsed_seconds":round(time.perf_counter()-start,3),"backend":backend,"note":note,"cancelled":control.cancelled.is_set(),"workers":workers,"settings":asdict(settings),"documents":documents}
    atomic_json(output/"run_summary.json",summary)
    # Finish reported by public wrapper after publishing images.
    summary["_errors"]=errors
    return summary,records

def run_batch(paths,output,settings=Settings(),progress=lambda *args:None,control=None):
    from .publish import workspace,sync
    public=Path(output).resolve();public.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    work=workspace(public)
    with FileLock(work/"batch.lock","Another batch is writing this output folder. Choose a different folder or wait."):
        summary,records=_run_batch(paths,work,settings,progress,control)
        progress({"type":"status","message":"Publishing advertisement images..."})
        summary["published_images"]=sync(public,records,prune=not (summary.get("cancelled",False) or summary.get("errors",0) or summary.get("unprocessed_pages",0)))
        summary["elapsed_seconds"]=round(time.perf_counter()-start,3)
        summary["output_folder"]=str(public)
        if summary.get("errors") or summary.get("cancelled") or summary.get("unprocessed_pages"):
            summary["note"]+=" Partial batch: previous tool-owned images are preserved. Retry failed/unprocessed pages before using this output as complete."
        errors=summary.pop("_errors",[])
        atomic_json(work/"run_summary.json",summary)
        progress({"type":"finish","summary":summary,"records":records,"errors":errors})
        return summary,records

def update_reviews(output, changes):
    if any(status not in {"pending","accepted","rejected"} for status in changes.values()): raise ValueError("Invalid review status")
    root=Path(output);f=root/"reviews.json"
    data=json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    data.update(changes);atomic_json(f,data)
    csv_path=root/"advertisements.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig",newline="") as inp:
            reader=csv.DictReader(inp);fields=reader.fieldnames;rows=list(reader)
        for row in rows:
            if row["path"] in changes:row["review"]=changes[row["path"]]
        write_csv(csv_path,rows,fields)
def update_review(output,path,status):
    update_reviews(output,{str(path):status})

def export_zip(records,destination,accepted_only=False):
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_STORED) as z:
        for r in records:
            if r.get("review")=="rejected" or (r.get("source")=="historical" and r.get("review")!="accepted") or (accepted_only and r.get("review")!="accepted"):continue
            p=Path(r["path"])
            if p.is_file():z.write(p,arcname=f"{p.parent.name}/{p.name}")

def add_manual_crop(output,doc_info,page_number,normalized):
    from .detect import Box
    import uuid
    root=Path(output);file=Path(doc_info["pdf"]);folder=Path(doc_info["folder"])
    if not folder.resolve().is_relative_to(root.resolve()):raise ValueError("Invalid output folder")
    x,y,w,h=map(float,normalized)
    if not (0<=x<1 and 0<=y<1 and 0<w<=1-x+.0001 and 0<h<=1-y+.0001):raise ValueError("Draw a rectangle within the page.")
    with fitz.open(file) as d:
        if not 1<=page_number<=len(d):raise ValueError("Page out of range.")
        page=d[page_number-1];H=1600;W=round(page.rect.width/page.rect.height*H)
        if w*W<3 or h*H<3:raise ValueError("Draw a larger crop.")
        b=Box(round(x*W),round(y*H),round(w*W),round(h*H),1.,"manual")
        filename=f"page_{page_number:04d}_manual_{uuid.uuid4().hex[:7]}.png"
        p=folder/filename;clip,wpx,hpx=crop_pdf(page,b,(H,W),p,300,3600)
    row={"pdf":str(file),"page":page_number,"file":filename,"path":str(p),"width":wpx,"height":hpx,"score":1.,"source":"manual","review":"accepted","duplicate_of":"","sha256":sha256(p),"box_pdf":clip,"box_normalized":normalized}
    m=root/"manual_crops.json"
    try:rows=json.loads(m.read_text(encoding="utf-8"))
    except Exception:rows=[]
    rows.append(row);atomic_json(m,rows)
    with (root/"advertisements.csv").open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;allrows=list(reader)
    allrows.append(row);write_csv(root/"advertisements.csv",allrows,fields)
    return row
