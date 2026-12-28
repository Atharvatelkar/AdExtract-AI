"""Cumulative labels, integrity and app/trainer exclusion."""
import os,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vm_adextract.training_store import add,stats,invalidate,source_pages,lock_path
from vm_adextract.engine import sha256
from vm_adextract.locks import FileLock
def row(p,ads,page=1):return dict(sha256=sha256(p),page=page,source_path=str(p),ads=ads,rejected=[])
def throws(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('Expected operation to stop safely')
def main():
    with tempfile.TemporaryDirectory() as t:
        os.environ['VM_ADEXTRACT_TRAINING_DIR']=str(Path(t)/'private')
        p=Path(t)/'doc1.pdf';q=Path(t)/'doc2.pdf';p.write_bytes(b'test-pdf-1');q.write_bytes(b'test-pdf-2')
        a=[.1,.1,.2,.2];b=[.5,.5,.3,.3];r=row(p,[a]);s=row(q,[b])
        assert add([r,row(p,[],2)])['negative_pages']==1
        assert add([s])['pages']==3 and stats()['pdfs']==2
        assert add([r,r])['duplicate_pages']==1 and len(source_pages())==3
        throws(lambda:add([r,row(p,[b])]))
        throws(lambda:add([row(q,[b,b])]))
        assert stats()['pages']==3
        invalidate((r['sha256'],r['page']));assert stats()['pages']==2
        add([r]);add([],scope=[(r['sha256'],r['page'])]);assert stats()['pages']==2
        with FileLock(lock_path()):throws(lambda:FileLock(lock_path()).__enter__())
        with FileLock(lock_path()):pass
        q.write_bytes(b'changed');throws(source_pages)
        q.write_bytes(b'test-pdf-2');assert len(source_pages())==2
        q.unlink();throws(source_pages)
    print('PASS: cumulative batch labels, exact duplicates, collision and stale-source rejection, zero-ad pages, invalidation, lock release')
if __name__=='__main__':main()
