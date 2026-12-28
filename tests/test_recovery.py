"""Exercise error isolation and cache verification against the included sample."""
from pathlib import Path
import sys,tempfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vm_adextract.engine import run_batch,Settings,sha256,Control
from vm_adextract.publish import workspace
def main():
 with tempfile.TemporaryDirectory() as t:
  root=Path(t);out=root/'out';p=ROOT/'demo'/'Newspaper_Demo.pdf';bad=root/'bad.pdf';bad.write_bytes(b'not a PDF')
  cfg=Settings(mode='Fast',device='CPU',workers=2)
  s,rows=run_batch([p],out,cfg);assert s['successful_pages']==4 and not s['errors'] and len(rows)
  before=len(list(out.rglob('*.png')))
  # Corrupt an internal cached crop; its page must run again, other pages resume.
  crop=Path(rows[0]['path']);original=rows[0]['sha256'];crop.write_bytes(b'broken')
  s,r=run_batch([p,bad],out,cfg);assert s['errors']==1 and s['successful_pages']==4 and s['cached_pages']==3
  assert sha256(crop)==original and len(list(out.rglob('*.png')))==before
  # A failed-only or cancelled batch must not erase the last successful output.
  s,_=run_batch([bad],out,cfg);assert s['errors']==1 and len(list(out.rglob('*.png')))==before
  ctrl=Control();ctrl.cancelled.set()
  s,_=run_batch([p],out,cfg,control=ctrl);assert s['cancelled'] and len(list(out.rglob('*.png')))==before
  print('PASS: corrupt cached crop regenerated, invalid PDF isolated, partial/failed/cancelled result preserves previous files')
if __name__=='__main__':main()
