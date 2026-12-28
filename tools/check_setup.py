"""Local launcher preflight: imports, runtime architecture, and actual model."""
from pathlib import Path
import struct,sys,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
try:
    if sys.version_info < (3,10) or struct.calcsize("P")!=8:
        raise RuntimeError("64-bit Python 3.10 or newer required (3.12 recommended).")
    import numpy,cv2,fitz,PIL,lightgbm
    from vm_adextract.engine import DEFAULT_MODEL
    from vm_adextract.detect import Detector
    Detector(DEFAULT_MODEL,device='CPU')
    print(f"Runtime ready: Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, LightGBM {lightgbm.__version__}")
except Exception as e:
    print(f"Setup check failed: {e}",file=sys.stderr)
    raise SystemExit(1)
