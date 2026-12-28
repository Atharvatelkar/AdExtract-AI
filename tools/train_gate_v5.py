"""Distill the full detector into a cheap shortlist with validation safety check."""
import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from lightgbm import Booster,LGBMRegressor
from vm_adextract.layout_v5 import gate_columns
ROOT=Path(__file__).resolve().parents[1]/'models'
def main():
 cache=Path(sys.argv[1]);ann=json.load(open(sys.argv[2]))
 config=json.loads((ROOT/'ad_v5_config.json').read_text());mix=config['mix']
 r=Booster(model_file=str(ROOT/'ad_quality_v5.txt'));c=Booster(model_file=str(ROOT/'ad_classifier_v5.txt'))
 ix=gate_columns()
 def scores(x):
  return (1-mix)*r.predict(x,num_threads=2)+mix*c.predict(x,num_threads=2)
 Fs=[];ys=[]
 for row in ann:
  if row['split']!='train':continue
  a=np.load(cache/f'{row["id"]:03d}.npz');x=a['x'][~a['ignored']]
  Fs.append(x[:,ix]);ys.append(scores(x))
 X=np.concatenate(Fs);y=np.concatenate(ys);print('gate training',X.shape,flush=True)
 g=LGBMRegressor(n_estimators=80,num_leaves=27,learning_rate=.085,min_child_samples=40,subsample=.83,subsample_freq=1,colsample_bytree=.85,n_jobs=4,reg_lambda=2,verbosity=-1,random_state=457)
 g.fit(X,y,sample_weight=np.where(y>config['threshold']-.15,5,1))
 g.booster_.save_model(str(ROOT/'ad_gate_v5.txt'))
 val=[]
 for row in ann:
  if row['split']!='val':continue
  a=np.load(cache/f'{row["id"]:03d}.npz');x=a['x'];s=scores(x);q=g.predict(x[:,ix],num_threads=1);val.append((q,s))
 # preserve all validation candidates eligible at even the Deep threshold
 t=max(.12,config['threshold']-.10);mins=[q[s>=t].min() for q,s in val if (s>=t).any()]
 gate=max(-.1,min(mins)-.04) if mins else -.1
 retain=np.mean(np.concatenate([q>=gate for q,s in val]))
 config['gate']=float(gate);config['validation_gate_retained_fraction']=float(retain)
 (ROOT/'ad_v5_config.json').write_text(json.dumps(config,indent=2))
 print('gate threshold',gate,'retained fraction',retain,'lower mode threshold',t,flush=True)
if __name__=='__main__':main()
