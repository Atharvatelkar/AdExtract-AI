"""Local historical matching, negative examples, and pending-output isolation."""
import sys,tempfile,zipfile,json,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import fitz
from vm_adextract.engine import sha256
from vm_adextract.historical import match_archive,resolve
from vm_adextract.reference_store import apply_matches
from vm_adextract.publish import sync, sync_one
def main():
 with tempfile.TemporaryDirectory() as d:
  t=Path(d);p=t/'Synthetic Daily.pdf';src=ROOT/'demo'/'Newspaper_Demo.pdf';p.write_bytes(src.read_bytes())
  with fitz.open(p) as f:
   pg=f[0];r=pg.rect
   # Distinct text + image region, rendered at the legacy DPI.
   box=[.10,.12,.60,.32];clip=fitz.Rect(r.width*.10,r.height*.12,r.width*.70,r.height*.44)
   img=pg.get_pixmap(matrix=fitz.Matrix(300/72,300/72),clip=clip,alpha=False).tobytes('png')
   wrong=f[2].get_pixmap(matrix=fitz.Matrix(300/72,300/72),clip=clip,alpha=False).tobytes('png')
  root=t/'work';folder=root/'doc';folder.mkdir(parents=True)
  docs=[dict(pdf=str(p),sha256=sha256(p),pages=4,folder=str(folder))]
  archive=t/'legacy.zip'
  good='Synthetic Daily_page_1_notice_0.png'
  with zipfile.ZipFile(archive,'w') as z:
   z.writestr(good,img);z.writestr('Synthetic Daily_page_1_notice_1.png',wrong)
   z.writestr('Missing Source_page_1_notice_0.png',img)
   z.writestr('Synthetic Daily_page_99_notice_0.png',img)
   z.writestr('../Synthetic Daily_page_1_notice_2.png',b'invalid PNG')
  r=match_archive(archive,docs)
  assert r['total']==5 and r['matched']==1,r
  m=r['matches'][0];assert m['image']==good
  from vm_adextract.training_store import overlap
  assert overlap(m['box'],box)>.95,m
  assert len(r['unmatched'])==4
  assert resolve(good,docs+docs)[0] is None
  s,new=apply_matches(root,docs,[],r,lambda *_:True,{})
  assert s['added']==1 and new[0]['review']=='pending'
  public=t/'public';sync(public,new)
  assert not list(public.rglob('*.png'))
  s,n=apply_matches(root,docs,new,r,lambda *_:True,{})
  assert not n and s['already_linked']==1
  new[0]['review']='accepted';sync_one(public,new[0]);assert len(list(public.rglob('*.png')))==1
  new[0]['review']='pending';sync_one(public,new[0]);assert not list(public.rglob('*.png'))
  s,n=apply_matches(root,docs,new,r,lambda *_:True,{str(folder)+':1':True})
  assert s['skipped_reviewed']==1 and not n
  print('PASS: exact visual location, wrong image / absent source / wrong page / corrupt ZIP member / ambiguous names rejected; pending suggestions unpublished; idempotence; reviewed page protected')
if __name__=='__main__':main()
