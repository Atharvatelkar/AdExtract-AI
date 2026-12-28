"""Offline local desktop-style dashboard, served only on loopback."""
from __future__ import annotations
import csv, json, mimetypes, multiprocessing, os, secrets, sys, threading, traceback, webbrowser
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from .engine import Settings,Control,run_batch,scan_inputs,update_reviews,export_zip,ROOT,add_manual_crop,render,atomic_json,sha256

from .publish import workspace,sync_one,sync_many
from .training_store import stats as corpus_stats,add as corpus_add,invalidate as corpus_invalidate,lock_path,root as corpus_root,clean_rows,read as corpus_read
from .locks import FileLock
from .historical import match_archive
from .reference_store import apply_matches, metadata as reference_metadata, read_box

STATIC=Path(__file__).with_name("static")
DEFAULT_OUTPUT=Path.home()/"Documents"/"VM AdExtract"/"Output_V7"
TOKEN=secrets.token_urlsafe(32)

class State:
    def __init__(self):
        self.lock=threading.RLock();self.control=Control();self.records=[];self.running=False
        self.event={"type":"idle","message":"Ready"};self.summary={};self.output=str(DEFAULT_OUTPUT);self.error="";self.thread=None;self.reference_busy=False;self.reference_stop=threading.Event();self.reference_status={};self.reference_thread=None
    def update(self,e):
        with self.lock:
            if e["type"]=="finish":
                self.summary=e["summary"];self.records=e["records"];self.running=False
                self.event={"type":"finish","message":"Processing completed"}
            else:self.event={**self.event,**e}
    def start(self,paths,output,mode,device,workers):
        with self.lock:
            if self.running or self.reference_busy:raise ValueError("A batch or historical import is already running.")
            files=scan_inputs(paths)
            if not files:raise ValueError("No PDF files found. Select PDFs or a folder.")
            if not output.strip():raise ValueError("Select an output folder.")
            if mode not in {"Fast","Balanced","Deep"} or device not in {"Auto","CPU"}:raise ValueError("Invalid settings.")
            self.control=Control();self.running=True;self.records=[];self.summary={};self.error="";self.output=str(Path(output).expanduser().resolve())
            self.event={"type":"status","message":"Preparing your batch…"};self.reference_status={}
            def work():
                try:run_batch(files,self.output,Settings(mode=mode,device=device,workers=workers),self.update,self.control)
                except Exception as e:
                    with self.lock:self.running=False;self.error=str(e);self.event={"type":"error","message":str(e)}
                    traceback.print_exc()
            self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
            return len(files)
    def load(self,output):
        with self.lock:
            if self.running or self.reference_busy:raise ValueError("Wait for the current batch or historical import to finish.")
            root=workspace(output)
            with (root/"advertisements.csv").open(encoding="utf-8-sig",newline="") as f:self.records=list(csv.DictReader(f))
            for row in self.records:row["score"]=float(row["score"]);row["page"]=int(row["page"])
            self.summary=json.loads((root/"run_summary.json").read_text(encoding="utf-8"));self.output=str(Path(output).resolve());self.event={"type":"finish","message":"Saved results loaded"};self.reference_status={}
    def public(self):
        with self.lock:return {"running":self.running,"paused":self.control.paused.is_set(),"cancelled":self.control.cancelled.is_set(),"event":self.event,"summary":self.summary,"count":len(self.records),"output":self.output,"error":self.error,"reference_busy":self.reference_busy}
S=State()

def pick(kind):
    try:
        import tkinter as tk
        from tkinter import filedialog
        window=tk.Tk();window.withdraw();window.attributes("-topmost",True)
        try:
            if kind=="files": return list(filedialog.askopenfilenames(parent=window,title="Select newspaper PDFs",filetypes=[("PDF documents","*.pdf")]))
            if kind=="folder": return filedialog.askdirectory(parent=window,title="Select a folder")
            if kind=="historical": return filedialog.askopenfilename(parent=window,title="Select old advertisement output ZIP",filetypes=[("ZIP archives","*.zip")])
            if kind=="zip": return filedialog.asksaveasfilename(parent=window,title="Save advertisement archive",defaultextension=".zip",filetypes=[("ZIP archive","*.zip")])
        finally:window.destroy()
    except Exception as e:raise ValueError("File picker unavailable. Enter the folder path manually.") from e

def review_key(doc,pg):
    return doc["folder"]+":"+str(pg)
def page_processed(doc,pg):
    try:
        data=json.loads((Path(doc["folder"])/f"page_{pg:04d}.json").read_text(encoding="utf-8"))
        return isinstance(data.get("ads"),list) and data.get("page")==pg
    except Exception:return False
def read_checks():
    f=workspace(S.output)/"page_reviews.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
def uncheck(doc,pg):
    # A subsequent edit invalidates complete labels rather than silently
    # continuing to train on a stale accepted/rejected snapshot.
    checks=read_checks();key=review_key(doc,pg)
    if checks.get(key):
        corpus_invalidate((doc["sha256"],pg))
        checks[key]=False;atomic_json(workspace(S.output)/"page_reviews.json",checks)
def lookup_doc(row):
    return next(d for d in S.summary.get("documents",[]) if d["pdf"]==row["pdf"])
def set_rows_review(rows,status):
    if status not in ("pending","accepted","rejected"):raise ValueError("Invalid review status")
    changed=[r for r in rows if r.get("review")!=status]
    if not changed:return
    pages={(r["pdf"],int(r["page"])):r for r in changed}
    for (_,pg),r in pages.items():uncheck(lookup_doc(r),pg)
    update_reviews(workspace(S.output),{r["path"]:status for r in changed})
    for r in changed:r["review"]=status
    S.summary["published_images"]=sync_many(S.output,changed)
def set_row_review(row,status):set_rows_review([row],status)

def refs():
    return reference_metadata(workspace(S.output))
def reference_pages():
    evidence=refs()
    return {(r["pdf"],int(r["page"])) for r in S.records if r["path"] in evidence}
def start_reference_import(source, bundled=False):
    with S.lock:
        if S.running or S.reference_busy:raise ValueError("Wait for the running operation.")
        docs=S.summary.get("documents",[])
        if not docs:raise ValueError("Process or load the corresponding source PDFs first.")
        root=workspace(S.output);S.reference_busy=True;S.reference_stop=threading.Event()
        S.reference_status={"state":"running","done":0,"total":0,"matched":0,"message":"Preparing historical import"}
        def update(e):
            with S.lock:S.reference_status={"state":"running",**e}
        def work():
            try:
                if bundled:
                    if not (ROOT/"demo"/"Historical_Matches_10_December.json").is_file():
                        raise ValueError("No private match manifest is included. Choose your own historical crop ZIP or folder.")
                    r=json.loads((ROOT/"demo"/"Historical_Matches_10_December.json").read_text(encoding="utf-8"))
                    update({"done":r["matched"],"total":r["matched"],"matched":r["matched"],"message":"Loading precomputed matches for identical PDFs"})
                else:r=match_archive(source,docs,update,S.reference_stop.is_set)
                with S.lock:
                    if S.reference_stop.is_set():
                        S.reference_status={"state":"cancelled","message":"Import stopped. No suggestions added."};return
                    S.reference_status={"state":"running","done":r["matched"],"total":r["matched"],"matched":r["matched"],"message":"Preparing candidate boxes for review"}
                # Busy flag blocks all state-changing UI calls during import.
                with FileLock(root/"batch.lock","Another operation is writing this output."):
                    summary,new=apply_matches(root,docs,S.records,r,page_processed,read_checks())
                with S.lock:
                    S.records.extend(new);S.summary["ads"]=len(S.records)
                    atomic_json(root/"run_summary.json",S.summary)
                    result={"state":"complete","total":r["total"],"done":r["completed"],"matched":r["matched"],"unmatched":len(r.get("unmatched",[])),"elapsed_seconds":r.get("elapsed_seconds"),"bundled":bundled,**summary,"details":(r.get("unmatched",[])+summary["failures"])[:250]}
                    S.reference_status=result;atomic_json(root/"reference_report.json",result)
            except Exception as e:
                with S.lock:S.reference_status={"state":"error","message":str(e)}
                traceback.print_exc()
            finally:
                with S.lock:S.reference_busy=False
        S.reference_thread=threading.Thread(target=work,daemon=True);S.reference_thread.start()

def finish_page(doc,pg,confirm,no_ads=False):
    # One explicit full-page confirmation replaces accept-all, mark and export.
    if not confirm:raise ValueError("Inspect the entire page and confirm all remaining boxes are correct.")
    if not 1<=pg<=doc["pages"] or not page_processed(doc,pg):raise ValueError("Retry the page before saving training labels.")
    rows=[r for r in S.records if r["pdf"]==doc["pdf"] and int(r["page"])==pg]
    if sha256(doc["pdf"])!=doc["sha256"]:raise ValueError("Original source PDF changed.")
    label={"pdf":Path(doc["pdf"]).name,"source_path":doc["pdf"],"sha256":doc["sha256"],"page":pg,"ads":[read_box(r) for r in rows if not no_ads and r.get("review")!="rejected"],"rejected":[read_box(r) for r in rows if no_ads or r.get("review")=="rejected"]}
    # Check overlapping duplicates BEFORE accepting any pending candidate.
    clean_rows([label])
    existing=corpus_read().get((doc["sha256"],pg))
    if existing and existing["source_path"]!=doc["pdf"]:clean_rows([existing,label])
    if no_ads:set_rows_review(rows,"rejected")
    else:set_rows_review([r for r in rows if r.get("review")=="pending"],"accepted")
    result=corpus_add([label]);checks=read_checks();checks[review_key(doc,pg)]=True
    atomic_json(workspace(S.output)/"page_reviews.json",checks)
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,payload,code=200,ctype="application/json; charset=utf-8"):
        data=payload if isinstance(payload,bytes) else str(payload).encode("utf-8") if isinstance(payload,str) else json.dumps(payload,ensure_ascii=False,default=str).encode("utf-8")
        self.send_response(code);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.end_headers();self.wfile.write(data)
    def authorized(self):
        return self.headers.get("X-VM-Token")==TOKEN and self.headers.get("Host","").split(":")[0] in {"127.0.0.1","localhost"}
    def do_GET(self):
        if self.headers.get("Host","").split(":")[0] not in {"127.0.0.1","localhost"}:return self.send({"error":"Local requests only"},403)
        u=urlparse(self.path)
        try:
            if u.path=="/":
                return self.send((STATIC/"index.html").read_text(encoding="utf-8").replace("__VM_TOKEN__",TOKEN),200,"text/html; charset=utf-8")
            if u.path in {"/app.css","/app.js"}:
                return self.send((STATIC/u.path[1:]).read_bytes(),200,mimetypes.guess_type(u.path)[0] or "text/plain")
            if not self.authorized():return self.send({"error":"Unauthorized"},403)
            q=parse_qs(u.query)
            if u.path=="/api/status":return self.send(S.public())
            if u.path=="/api/reference-status":
                with S.lock:
                    root=workspace(S.output);r=S.reference_status
                    if not r and (root/"reference_report.json").exists():r=json.loads((root/"reference_report.json").read_text(encoding="utf-8"))
                    return self.send({**r,"busy":S.reference_busy,"available_pages":len(reference_pages()),"loaded":bool(S.summary.get("documents"))})

            if u.path=="/api/training-status":
                from .engine import BASE_MODEL,DEFAULT_MODEL
                report=corpus_root()/"training_runs"/"latest_validation.json"
                last=None
                if report.is_file():
                    try:
                        d=json.loads(report.read_text(encoding="utf-8"))
                        last={k:d[k] for k in ("current_holdout","candidate_holdout","promotion_passed") if k in d}
                    except (OSError,ValueError,KeyError):pass
                return self.send({**corpus_stats(),"active_model":"Private trained model" if DEFAULT_MODEL!=BASE_MODEL else "Bundled model","latest_validation":last})
            if u.path=="/api/errors":
                with S.lock:
                    p=workspace(S.output)/"errors.csv"
                    if not p.is_file():return self.send({"items":[]})
                    with p.open(encoding="utf-8-sig",newline="") as f:items=list(csv.DictReader(f))
                return self.send({"items":items[:250],"total":len(items)})
            if u.path=="/api/demo":
                return self.send({"files":[str(ROOT/"demo"/"Newspaper_Demo.pdf")],"output":str(DEFAULT_OUTPUT/"Demo")})
            if u.path=="/api/results":
                with S.lock:
                    query=q.get("q",[""])[0].lower();review=q.get("review",["all"])[0];offset=max(0,int(q.get("offset",["0"])[0]));limit=min(100,max(1,int(q.get("limit",["30"])[0])))
                    rows=[{"id":i,**r} for i,r in enumerate(S.records) if (review=="all" or r.get("review","pending")==review) and (not query or query in Path(r["pdf"]).name.lower())]
                    summary={k:sum(r.get("review","pending")==k for r in S.records) for k in ("pending","accepted","rejected")}
                    return self.send({"items":rows[offset:offset+limit],"total":len(rows),"review_counts":summary})
            if u.path=="/api/preview":
                i=int(q["id"][0])
                with S.lock: p=Path(S.records[i]["path"])
                from PIL import Image
                import io
                with Image.open(p) as im:
                    im.thumbnail((1150,1400)); out=io.BytesIO();im.convert("RGB").save(out,format="JPEG",quality=87)
                return self.send(out.getvalue(),200,"image/jpeg")
            if u.path=="/api/page-index":
                with S.lock:
                    try:checks=json.loads((workspace(S.output)/"page_reviews.json").read_text(encoding="utf-8"))
                    except Exception:checks={}
                    all_pages=[(i,pg,doc["folder"]+":"+str(pg)) for i,doc in enumerate(S.summary.get("documents",[])) for pg in range(1,doc["pages"]+1)]
                    after=(int(q.get("doc",["0"])[0]),int(q.get("page",["0"])[0]))
                    historical=q.get("historical",["0"])[0]=="1"
                    marked=reference_pages() if historical else set()
                    saved=set(corpus_read())
                    unchecked=[(i,pg) for i,pg,key in all_pages if not checks.get(key) and (S.summary["documents"][i]["sha256"],pg) not in saved and (not historical or (S.summary["documents"][i]["pdf"],pg) in marked)]
                    order=[x for x in unchecked if x>after]+[x for x in unchecked if x<=after]
                    next_page=next((x for x in order if page_processed(S.summary["documents"][x[0]],x[1])),None)
                    return self.send({"total":len(all_pages),"checked":sum(bool(checks.get(key)) for _,_,key in all_pages),"next":next_page})
            if u.path=="/api/page-info":
                with S.lock:
                    doc=S.summary["documents"][int(q["doc"][0])];pg=int(q["page"][0])
                    if pg<1 or pg>doc["pages"]:raise ValueError("Page out of range")
                    rows=[]; evidence=refs()
                    for i,r in enumerate(S.records):
                        if r["pdf"]==doc["pdf"] and int(r["page"])==pg:
                            item={"id":i,**r,"historical_match":evidence.get(r["path"])}
                            if isinstance(item.get("box_normalized"),str):item["box_normalized"]=json.loads(item["box_normalized"])
                            rows.append(item)
                    key=doc["folder"]+":"+str(pg)
                    try:checked=json.loads((workspace(S.output)/"page_reviews.json").read_text(encoding="utf-8"))
                    except Exception:checked={}
                    manifest=Path(doc["folder"])/f"page_{pg:04d}.json"
                    return self.send({"items":rows,"checked":bool(checked.get(key)),"processed":page_processed(doc,pg),"page":pg,"pages":doc["pages"]})
            if u.path=="/api/page":
                import fitz,io
                from PIL import Image
                with S.lock:doc=S.summary["documents"][int(q["doc"][0])]
                with fitz.open(doc["pdf"]) as d:
                    page=d[int(q["page"][0])-1];rgb=render(page,1450);im=Image.fromarray(rgb);buf=io.BytesIO();im.save(buf,format="JPEG",quality=90)
                return self.send(buf.getvalue(),200,"image/jpeg")
            if u.path=="/api/pick":return self.send({"value":pick(q.get("kind",["folder"])[0])})
            return self.send({"error":"Not found"},404)
        except Exception as e:return self.send({"error":str(e)},400)
    def do_POST(self):
        if not self.authorized():return self.send({"error":"Unauthorized"},403)
        try:
            length=int(self.headers.get("Content-Length",0))
            if length>2*1024*1024:return self.send({"error":"Request too large"},413)
            d=json.loads(self.rfile.read(length) or b"{}");path=urlparse(self.path).path
            if path=="/api/reference-stop":
                S.reference_stop.set();return self.send({"ok":True})
            if path=="/api/reference-start":
                start_reference_import(d.get("path",""),bool(d.get("bundled")));return self.send({"ok":True})
            if S.reference_busy:raise ValueError("Wait for the historical import to finish.")
            if path=="/api/page-finish":
                with S.lock:
                    if S.running:raise ValueError("Wait for processing to finish.")
                    doc=S.summary["documents"][int(d["doc"])];r=finish_page(doc,int(d["page"]),bool(d.get("confirmed")),bool(d.get("no_ads")))
                    return self.send({"ok":True,"corpus":r})

            if path=="/api/start":
                count=S.start(d["paths"],d["output"],d.get("mode","Deep"),d.get("device","Auto"),int(d.get("workers",0)));return self.send({"files":count})
            if path=="/api/control":
                action=d.get("action")
                if action=="pause": S.control.pause()
                elif action=="resume": S.control.resume()
                elif action=="stop": S.control.cancel()
                else:raise ValueError("Unknown action.")
                return self.send({"ok":True})
            if path=="/api/load":S.load(d["output"]);return self.send({"ok":True})
            if path=="/api/review":
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    row=S.records[int(d["id"])];set_row_review(row,d["status"])
                return self.send({"ok":True})
            if path=="/api/page-check":
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    doc=S.summary["documents"][int(d["doc"])];pg=int(d["page"])
                    if not 1<=pg<=doc["pages"]:raise ValueError("Invalid page")
                    if d.get("checked") and not page_processed(doc,pg):raise ValueError("This page did not finish processing. Retry the batch before marking it reviewed.")
                    if not d.get("checked"):uncheck(doc,pg)
                    if d.get("checked") and any(r["pdf"]==doc["pdf"] and int(r["page"])==pg and r.get("review")=="pending" for r in S.records):raise ValueError("Accept or reject every pending crop before marking this page reviewed.")
                    file=workspace(S.output)/"page_reviews.json"
                    try:reviews=json.loads(file.read_text(encoding="utf-8"))
                    except Exception:reviews={}
                    key=doc["folder"]+":"+str(pg)
                    reviews[key]=bool(d["checked"]);atomic_json(file,reviews)
                return self.send({"ok":True})
            if path=="/api/page-review":
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    doc=S.summary["documents"][int(d["doc"])];pg=int(d["page"]);row=S.records[int(d["id"])]
                    if row["pdf"]!=doc["pdf"] or int(row["page"])!=pg:raise ValueError("Wrong page")
                    set_row_review(row,d["status"])
                return self.send({"ok":True})
            if path=="/api/manual":
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    doc=S.summary["documents"][int(d["doc"])]
                    pg=int(d["page"])
                    if not 1<=pg<=doc["pages"] or not page_processed(doc,pg):raise ValueError("Retry the page before adding training crops.")
                    uncheck(doc,pg)
                    row=add_manual_crop(workspace(S.output),doc,pg,d["box"]);S.records.append(row);S.summary["published_images"]=sync_one(S.output,row);S.summary["ads"]=len(S.records)
                return self.send({"ok":True})
            if path=="/api/page-accept-remaining":
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    doc=S.summary["documents"][int(d["doc"])];pg=int(d["page"])
                    if not page_processed(doc,pg):raise ValueError("Retry this page first.")
                    if not d.get("confirmed"):raise ValueError("Confirm all remaining crops are correct.")
                    set_rows_review([row for row in S.records if row["pdf"]==doc["pdf"] and int(row["page"])==pg and row.get("review")=="pending"],"accepted")
                return self.send({"ok":True})
            if path=="/api/export-labels":
                # Only successfully processed, explicitly checked, complete pages
                # enter the private corpus; a zero-ad checked page is a valid negative.
                from .engine import sha256
                with S.lock:
                    if S.running:raise ValueError("Wait until the batch ends.")
                    root=workspace(S.output);checks=read_checks()
                    by_page={}
                    for r in S.records:by_page.setdefault((r["pdf"],int(r["page"])),[]).append(r)
                    labels=[]
                    for doc in S.summary.get("documents",[]):
                        verified=False
                        for pg in range(1,doc["pages"]+1):
                            if not checks.get(review_key(doc,pg)) or not page_processed(doc,pg):continue
                            rr=by_page.get((doc["pdf"],pg),[])
                            if any(r.get("review")=="pending" for r in rr):continue
                            if not verified:
                                src=Path(doc["pdf"])
                                if not src.is_file() or sha256(src)!=doc["sha256"]:raise ValueError("Source PDF changed or is missing: "+src.name)
                                verified=True
                            def box(r):
                                v=r["box_normalized"];return json.loads(v) if isinstance(v,str) else v
                            labels.append({"pdf":Path(doc["pdf"]).name,"source_path":doc["pdf"],"sha256":doc["sha256"],"page":pg,"ads":[box(r) for r in rr if r.get("review")=="accepted"],"rejected":[box(r) for r in rr if r.get("review")=="rejected"]})
                    if not labels:raise ValueError("No fully reviewed processed pages. Mark pages reviewed first.")
                    result=corpus_add(labels)
                    destination=root/"reviewed_training_labels.json"
                    atomic_json(destination,{"format":"VM AdExtract reviewed labels v2","pages":labels})
                return self.send({"path":str(destination),"pages":len(labels),"corpus":result})
            if path=="/api/export":
                with S.lock:
                    if S.running:raise ValueError("Wait until processing ends.")
                    destination=Path(d["destination"]).expanduser()
                    if destination.suffix.lower()!=".zip":destination=destination.with_suffix(".zip")
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    export_zip(S.records,destination,bool(d.get("accepted_only")))
                return self.send({"path":str(destination)})
            if path=="/api/open":
                with S.lock:p=Path(S.records[int(d["id"])]["pdf"]) if "id" in d else Path(S.output)
                if not p.exists():raise ValueError("File or folder does not exist.")
                if sys.platform=="win32":os.startfile(str(p))
                else:import subprocess;subprocess.Popen(["xdg-open",str(p)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                return self.send({"ok":True})
            if path=="/api/shutdown":
                if S.running:raise ValueError("Stop the batch before closing the application.")
                self.send({"ok":True});threading.Thread(target=self.server.shutdown,daemon=True).start();return
            return self.send({"error":"Not found"},404)
        except Exception as e:return self.send({"error":str(e)},400)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--no-browser",action="store_true");p.add_argument("--port",type=int,default=0);a=p.parse_args()
    httpd=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    url=f"http://127.0.0.1:{httpd.server_port}/"
    print("VM AdExtract is running locally:",url,flush=True)
    if not a.no_browser:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:httpd.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if S.reference_busy:
            S.reference_stop.set()
            if S.reference_thread:S.reference_thread.join()
        if S.running:
            S.control.cancel()
            if S.thread:S.thread.join()
        httpd.server_close()

if __name__=="__main__":
    multiprocessing.freeze_support()
    try:
        with FileLock(lock_path(),"VM AdExtract or private training is already running. Close the other window first."):main()
    except RuntimeError as e:print(e,flush=True);raise SystemExit(1)
