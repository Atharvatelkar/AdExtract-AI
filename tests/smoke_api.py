"""Cross-platform local API end-to-end smoke test using included sample PDF."""
import sys,subprocess,re,json,time,tempfile,zipfile,os,shutil
from pathlib import Path
from urllib.request import urlopen,Request
ROOT=Path(__file__).resolve().parents[1]
def main():
 with tempfile.TemporaryDirectory(prefix="vm_adextract_test_") as temp:
  proc=subprocess.Popen([sys.executable,"-m","vm_adextract.app","--no-browser","--port","0"],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","VM_ADEXTRACT_TRAINING_DIR":str(Path(temp)/"private_training")})
  try:
   url=proc.stdout.readline().strip().split()[-1]; assert url.startswith("http://127.0.0.1:")
   html=urlopen(url).read().decode();token=re.search(r'name="vm-token" content="([^"]+)"',html).group(1)
   assert "Batch processing" in html
   def api(path,data=None,raw=False):
    req=Request(url.rstrip("/")+path,headers={"X-VM-Token":token,"Content-Type":"application/json"},data=None if data is None else json.dumps(data).encode())
    with urlopen(req,timeout=40) as response:
     res=response.read()
    return res if raw else json.loads(res)
   demo=api("/api/demo");output=str(Path(temp)/"out")
   duplicate=Path(temp)/"Exact_Duplicate.pdf";shutil.copy2(demo["files"][0],duplicate);demo["files"].append(str(duplicate))
   print("Demo:",demo,flush=True)
   a=api("/api/start",{"paths":demo["files"],"output":output,"mode":"Balanced","device":"CPU","workers":2});assert a["files"]==2
   end=time.time()+120
   while time.time()<end:
    s=api("/api/status")
    if not s["running"]:break
    time.sleep(.25)
   print("Status",s["summary"],flush=True);assert s["summary"]["completed"]==8 and s["summary"]["errors"]==0 and s["summary"]["reused_duplicate_pages"]==4
   rows=api("/api/results");assert rows["total"]>0
   x=next(r for r in rows["items"] if r["page"]!=1);assert api("/api/preview?id="+str(x["id"]),raw=True).startswith(b"\xff\xd8")
   assert api("/api/review",{"id":x["id"],"status":"accepted"})["ok"]
   assert api("/api/page?doc=0&page=1",raw=True).startswith(b"\xff\xd8")
   assert api("/api/manual",{"doc":0,"page":1,"box":[.04,.12,.90,.80]})["ok"]
   dest=str(Path(temp)/"test.zip")
   api("/api/export",{"destination":dest,"accepted_only":True})
   with zipfile.ZipFile(dest) as z:assert len(z.namelist())==2
   api("/api/load",{"output":output});assert api("/api/results?review=accepted")["total"]==2
   info=api("/api/page-info?doc=0&page=1");assert info["processed"]
   for r in info["items"]:
    if r["review"]=="pending":api("/api/page-review",{"doc":0,"page":1,"id":r["id"],"status":"rejected"})
   assert api("/api/page-check",{"doc":0,"page":1,"checked":True})["ok"]
   assert api("/api/page-info?doc=0&page=1")["checked"]
   assert api("/api/export-labels",{})["pages"]==1
   assert api("/api/training-status")["pages"]==1
   # Edit of a checked page invalidates its training snapshot.
   info=api("/api/page-info?doc=0&page=1")
   manual=next(r for r in info["items"] if r["source"]=="manual")
   api("/api/page-review",{"doc":0,"page":1,"id":manual["id"],"status":"rejected"})
   assert not api("/api/page-info?doc=0&page=1")["checked"]
   assert api("/api/training-status")["pages"]==0
   api("/api/page-review",{"doc":0,"page":1,"id":manual["id"],"status":"accepted"})
   api("/api/page-check",{"doc":0,"page":1,"checked":True})
   assert api("/api/export-labels",{})["corpus"]["pages"]==1
   assert not (Path(output)/"pages.csv").exists()
   assert all(p.suffix.lower()==".png" for p in Path(output).rglob("*") if p.is_file())
   # Rejection removes published image, while internal preview is still available.
   pending=api("/api/results?review=pending")["items"]
   if pending:
    before=len(list(Path(output).rglob("*.png")))
    i=pending[0]["id"];api("/api/review",{"id":i,"status":"rejected"})
    assert len(list(Path(output).rglob("*.png")))==before-1
    assert api("/api/preview?id="+str(i),raw=True).startswith(b"\xff\xd8")


   api("/api/start",{"paths":demo["files"],"output":output,"mode":"Balanced","device":"CPU","workers":2})
   end=time.time()+60
   while time.time()<end:
    s=api("/api/status")
    if not s["running"]:break
    time.sleep(.25)
   assert s["summary"]["cached_pages"]==4 and s["summary"]["reused_duplicate_pages"]==4
   assert api("/api/results?review=accepted")["total"]==2
   print("PASS: local UI API, PDF extraction, preview, manual crop, review, ZIP export, load, resume, duplicate PDF reuse, page review and label export",flush=True)
   api("/api/shutdown",{})
  finally:
   if proc.poll() is None:proc.terminate()
if __name__=="__main__":main()
