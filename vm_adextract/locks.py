"""Nonblocking process locks on both Windows and Unix; released on process exit."""
from pathlib import Path
import os
class FileLock:
    def __init__(self,path,message='Another VM AdExtract operation is already using these files.'):
        self.path=Path(path);self.message=message;self.file=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        f=self.path.open('a+b')
        try:
            f.seek(0,2)
            if f.tell()==0:f.write(b'\0');f.flush()
            f.seek(0)
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            f.close();raise RuntimeError(self.message) from None
        self.file=f;return self
    def __exit__(self,*args):
        if self.file:
            try:
                self.file.seek(0)
                if os.name=='nt':
                    import msvcrt;msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
                else:
                    import fcntl;fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            finally:self.file.close();self.file=None
