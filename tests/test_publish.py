import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vm_adextract.publish import workspace,sync,sync_one,digest,manifest
def main():
 with tempfile.TemporaryDirectory() as t:
  out=Path(t)/'Output';out.mkdir();w=workspace(out);w.mkdir()
  source=w/'crop.png';source.write_bytes(b'advertisement-original')
  row=dict(path=str(source),pdf='newspaper.pdf',sha256=digest(source),review='pending')
  unrelated=out/'notes.txt';unrelated.write_text('keep')
  assert sync(out,[row])==1
  dest=Path(manifest(out)[str(source)]['path'])
  assert dest.read_bytes()==source.read_bytes()
  assert not any(p.suffix in ('.json','.csv') for p in out.rglob('*'))
  # Reject removes only tool-owned unchanged image.
  row['review']='rejected';sync_one(out,row);assert not dest.exists() and unrelated.exists()
  row['review']='accepted';sync_one(out,row);assert dest.exists()
  # A user's modified image survives later rejection/rerun.
  dest.write_bytes(b'user edited this');row['review']='rejected';sync_one(out,row);assert dest.read_bytes()==b'user edited this'
  row['review']='accepted';sync_one(out,row);dest2=Path(manifest(out)[str(source)]['path']);assert dest2!=dest and dest2.exists()
  sync(out,[]);assert not dest2.exists() and dest.exists()
 print('PASS: image-only publication, rejection syncing, user-file preservation')
if __name__=='__main__':main()
