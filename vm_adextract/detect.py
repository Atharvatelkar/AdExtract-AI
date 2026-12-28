"""V5 precise-layout search and learned crop quality model."""
from pathlib import Path
import json,time,cv2,numpy as np
from .regions import Box,normalized,image_transforms
from .selection import select
from .layout_v5 import Page,image
from lightgbm import Booster
from .stacks_v5 import boxes as stack_boxes
class Detector:
    def __init__(self,model=None,device='Auto',threads=1,mode='Balanced'):
        p=Path(model) if model else Path(__file__).resolve().parents[1]/'models/ad_quality_v5.txt'
        self.session=None;self.accelerated=False;self.backend='CPU / V7 precise-layout model'
        self.note='Automatic images are unverified. Review remains optional; missed or false crops are possible.'
        try:
            self.rank=Booster(model_file=str(p))
            self.complete=Booster(model_file=str(p.with_name('ad_classifier_v5.txt')))
            self.config=json.loads(p.with_name('ad_v5_config.json').read_text())
            self.gate=Booster(model_file=str(p.with_name('ad_gate_v5.txt')))
            if self.rank.num_feature()!=287 or self.complete.num_feature()!=287 or self.gate.num_feature()!=126:
                raise ValueError('Incompatible model feature schema')
            vals=[float(self.config[k]) for k in ('mix','threshold','overlap','gate')]
            if not all(np.isfinite(vals)) or not (0<=vals[0]<=1 and .12<=vals[1]<=1 and 0<vals[2]<=1 and -.5<=vals[3]<=1):
                raise ValueError('Invalid model thresholds')

        except Exception as e:
            raise RuntimeError('Trained model is incomplete. Re-extract the complete V7 archive. '+str(e)) from e
        if device!='CPU':
            backends=[]
            try:
                if cv2.cuda.getCudaEnabledDeviceCount()>0:backends.append('CUDA')
            except Exception:pass
            try:
                if cv2.ocl.haveOpenCL():
                    cv2.ocl.setUseOpenCL(True)
                    if cv2.ocl.useOpenCL():backends.append('OpenCL')
            except Exception:pass
            if backends:
                test=np.random.default_rng(42).integers(0,256,(1050,740,3),np.uint8)
                cpu=image_transforms(test,False)
                for be in backends:
                    try:
                        gpu=image_transforms(test,be)
                        if not all(np.array_equal(x,y) for x,y in zip(cpu,gpu)):continue
                        t=time.perf_counter()
                        for _ in range(4):image_transforms(test,False)
                        tc=time.perf_counter()-t;t=time.perf_counter()
                        for _ in range(4):image_transforms(test,be)
                        if time.perf_counter()-t<tc*.9:
                            self.accelerated=be;self.backend=be+' image transforms / CPU V7 ranking';break
                    except Exception:continue
            if self.accelerated!='OpenCL':
                try:cv2.ocl.setUseOpenCL(False)
                except Exception:pass
    def predict(self,rgb,mode='Balanced',native=None):
        H,W=rgb.shape[:2]
        page=image(rgb,1320);h,w=page.shape[:2]
        pg=Page(page,native,accelerated=self.accelerated);bs=pg.propose(mode)
        if not bs:return []
        # Cheap gate discards easy editorial/background proposals. Keep extra margin
        # relative to the held-out validation safety threshold in normal modes.
        cheap=pg.features(bs,cheap=True);q=self.gate.predict(cheap,num_threads=1)
        min_gate=self.config['gate']-({'Fast':0.,'Balanced':.06,'Deep':.10}.get(mode,.06))
        ix=np.flatnonzero(q>=min_gate);bs=[bs[i] for i in ix];mix=self.config['mix']
        def score(seq):
            if not seq:return np.empty(0,float)
            f=pg.features(seq);s=(1-mix)*self.rank.predict(f,num_threads=1)
            if mix:s+=mix*self.complete.predict(f,num_threads=1)
            return s
        t=self.config['threshold']+({'Fast':.06,'Balanced':0,'Deep':-.10}.get(mode,0))
        rescue=stack_boxes(pg) if mode=='Deep' else []
        combined=score(bs+rescue);scores=combined[:len(bs)];ss=combined[len(bs):]
        picked,extra=select(normalized(bs,page.shape),scores,t,self.config['overlap'],normalized(rescue,page.shape),ss)
        selected=[(bs[i],float(scores[i])) for i in picked]+[(rescue[i],float(ss[i])) for i in extra]
        out=[]
        for b,s in selected:
            l=round(b.x*W/w);t0=round(b.y*H/h);r=round((b.x+b.w)*W/w);B=round((b.y+b.h)*H/h)
            out.append(Box(l,t0,max(1,r-l),max(1,B-t0),float(np.clip(s,0,1)),b.source))
        return sorted(out,key=lambda b:(b.y,b.x))
