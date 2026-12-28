from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vm_adextract.training_store import lock_path
from vm_adextract.locks import FileLock
try:
    with FileLock(lock_path(),"Close the application and trainer first."):
        models=Path(__file__).resolve().parents[1]/'models'
        private=models/'private'
        if private.exists():
            backup=models/f'private_disabled_{time.time_ns()}';private.rename(backup)
            print('Bundled model restored. Private model backup preserved:',backup.name)
        else:print('Bundled model is already active.')
except Exception as e:print(e);raise SystemExit(1)
