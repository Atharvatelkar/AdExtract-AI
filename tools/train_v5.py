"""Train compact native LightGBM crop rankers from manual page annotations."""
import os,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault('OMP_NUM_THREADS','2')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,fitz,numpy as np
from lightgbm import LGBMClassifier,LGBMRegressor
from fit_v3 import match,metrics
from vm_adextract.layout_v5 import Page,image,normalized,iou_matrix
from vm_adextract.native_v5 import extract
from vm_adextract.tree_model import choose
from vm_adextract.engine import render
ROOT=Path(__file__).resolve().parents[1]
def prep(q):
 p,dat,cache=q;cv2.setNumThreads(1);dst=Path(cache)/f'{p["id"]:03d}.npz'
 if dst.is_file():return
 with fitz.open(Path(dat)/p['pdf']) as doc:
  pg=doc[p['page']-1];rgb=image(render(pg,1500));nat=extract(pg)
 page=Page(rgb,nat);bs=page.propose();a=normalized(bs,rgb.shape);truth=np.array(p['ads']).reshape(-1,4)
 m=iou_matrix(a,truth);target=m.max(1) if len(truth) else np.zeros(len(a));cov=m.max(0) if m.size else np.zeros(len(truth))
 ign=np.array(p['ignore']).reshape(-1,4)
 if len(ign):
  inter=np.maximum(0,np.minimum(a[:,None,:2]+a[:,None,2:],ign[None,:,:2]+ign[None,:,2:])-np.maximum(a[:,None,:2],ign[None,:,:2])).prod(2)
  ignored=(inter/np.maximum(1e-9,a[:,None,2:].prod(2))).max(1)>.5
 else:ignored=np.zeros(len(a),bool)
 # Retain all real proposals near ads and sufficient varied background proposals.
 if p['split']=='train':
  rng=np.random.default_rng(p['id']);pos=np.flatnonzero((target>=.25)&~ignored);neg=np.flatnonzero((target<.25)&~ignored)
  # include frame negatives and high-overlap difficult negatives
  k=min(len(neg),1300)
  idx=np.r_[pos,rng.choice(neg,k,replace=False)]
  idx=np.sort(idx)
 else:idx=np.arange(len(bs))
 bs=[bs[i] for i in idx]
 f=page.features(bs)
 # Every annotation gets balanced training emphasis regardless of how many overlapping proposals are generated.
 if len(truth):
  groups=m.argmax(1);counts=np.bincount(groups[target>=.5],minlength=len(truth));weights=np.where(target>=.5,np.clip(15/np.sqrt(np.maximum(1,counts[groups])),.6,3.0),1.0)
 else:weights=np.ones(len(a))
 np.savez_compressed(dst,x=f,boxes=a[idx],target=target[idx],ignored=ignored[idx],coverage=cov,weights=weights[idx])
def main():
 data,ann,cache=sys.argv[1:4];cache=Path(cache);cache.mkdir(exist_ok=True,parents=True)
 pages=[p for p in json.load(open(ann)) if p['split'] in ('train','val')]
 with ProcessPoolExecutor(4) as ex:
  for i,_ in enumerate(ex.map(prep,[(p,data,cache) for p in pages]),1):
   if i%10==0:print('prep',i,flush=True)
 tr=[np.load(cache/f'{p["id"]:03d}.npz') for p in pages if p['split']=='train'];X=np.concatenate([a['x'][~a['ignored']] for a in tr]);y=np.concatenate([a['target'][~a['ignored']] for a in tr])
 weights=np.concatenate([a['weights'][~a['ignored']] for a in tr]);print('training',X.shape,'positive',sum(y>=.5),flush=True)
 kw=dict(n_estimators=230,num_leaves=31,learning_rate=.06,subsample=.85,subsample_freq=1,colsample_bytree=.8,min_child_samples=45,reg_lambda=3,verbosity=-1,n_jobs=4,random_state=43)
 cls=LGBMClassifier(**kw);cls.fit(X,y>=.50,sample_weight=weights*np.where(y>=.7,4,np.where(y>=.5,2.2,np.where(y>=.2,1.3,.65))))
 reg=LGBMRegressor(**kw);reg.fit(X,y**1.5,sample_weight=weights*np.where(y>=.5,3,np.where(y>=.2,1.5,.65)))
 cls.booster_.save_model(str(ROOT/'models/ad_classifier_v5.txt'));reg.booster_.save_model(str(ROOT/'models/ad_quality_v5.txt'))
 val=[]
 for p in pages:
  if p['split']!='val':continue
  a=np.load(cache/f'{p["id"]:03d}.npz');x=a['x'];r=reg.predict(x);c=cls.predict_proba(x)[:,1]
  val.append((p,a['boxes'],r,c,a['coverage']))
 cov=np.concatenate([v[-1] for v in val]);print('val oracle',[(t,float((cov>=t).mean())) for t in (.5,.75)],flush=True)
 opts=[]
 for mix in (0,.25,.5,.75,1):
  for t in np.arange(.20,.85,.025):
   for ov in (.35,.5,.65,.8):
    a=np.zeros(3,int)
    for p,b,r,c,_ in val:
     s=(1-mix)*r+mix*c;ix=choose(b,s,t,ov);a+=match(b[ix],p['ads'],p['ignore'])
    m=metrics(a);P,R=m['precision'],m['recall'];f2=5*P*R/(4*P+R+1e-9);opts.append((f2 if P>=.55 else -1.,mix,float(t),ov,m))
 opts.sort(reverse=True,key=lambda z:z[0]);print('validation top',opts[:15],flush=True)
 best=opts[0];(ROOT/'models/ad_v5_config.json').write_text(json.dumps(dict(mix=best[1],threshold=best[2],overlap=best[3],validation=best[4]),indent=2))
if __name__=='__main__':main()
