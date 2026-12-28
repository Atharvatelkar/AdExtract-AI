"""Private cumulative model training. Source PDFs never leave the machine."""
from __future__ import annotations
import argparse,json,os,sys,tempfile,shutil,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,cv2,fitz
from lightgbm import Booster,LGBMClassifier,LGBMRegressor
from fit_v3 import match,metrics
from vm_adextract.layout_v5 import Page,image,normalized,iou_matrix,gate_columns
from vm_adextract.native_v5 import extract
from vm_adextract.stacks_v5 import boxes as stack_boxes
from vm_adextract.selection import select
from vm_adextract.detect import Detector
from vm_adextract.engine import render,BASE_MODEL,DEFAULT_MODEL,worker_capacity
from vm_adextract.training_store import source_pages,root,stats,lock_path
from vm_adextract.locks import FileLock

MODELS=ROOT/'models'
def split_docs(pages):
    groups=sorted({p['doc'] for p in pages});count=len(pages)
    if count<24 or len(groups)<4 or sum(len(p['ads']) for p in pages)<20:
        raise ValueError('Need at least 24 fully reviewed pages, 4 distinct PDF files, and 20 genuine ads. Review more varied pages and save labels.')
    n=max(1,round(len(groups)*.2));rng=np.random.default_rng(2026);opts=[]
    for _ in range(300):
        order=rng.permutation(groups);cal=set(order[:n]);test=set(order[n:2*n])
        a=[p for p in pages if p['doc'] in cal];b=[p for p in pages if p['doc'] in test];c=[p for p in pages if p['doc'] not in cal|test]
        if len(a)<4 or len(b)<4 or len(c)<10 or any(sum(len(p['ads']) for p in v)<4 for v in (a,b,c)):continue
        cost=abs(len(a)/count-.2)+abs(len(b)/count-.2)+.05*sum(not any(not p['ads'] for p in v) for v in (a,b,c))
        opts.append((cost,cal,test))
    if not opts:raise ValueError('Cannot make useful train/calibration/held-out groups without mixing PDFs. Add reviewed pages from more different newspapers, including zero-ad and ad-rich pages.')
    _,cal,test=min(opts,key=lambda x:x[0])
    for p in pages:p['split']='calibration' if p['doc'] in cal else 'holdout' if p['doc'] in test else 'train'
    return pages

_GATES={}
def prep_private(args):
    p,cache,current=args;cv2.setNumThreads(1)
    dst=Path(cache)/f'{p["id"]:04d}.npz'
    with fitz.open(p['pdf']) as d:
        pg=d[p['page']-1];rgb=image(render(pg,1700));nat=extract(pg)
    page=Page(rgb,nat);bs=page.propose('Deep');b=normalized(bs,rgb.shape)
    truth=np.asarray(p['ads'],float).reshape(-1,4);m=iou_matrix(b,truth)
    target=m.max(1) if len(truth) else np.zeros(len(b));coverage=m.max(0) if m.size else np.zeros(len(truth))
    if p['split']=='train':
        rng=np.random.default_rng(p['id']+91);selected=[]
        # Per-annotation positive/near-miss sampling; large ads cannot overwhelm
        # small ads simply by generating more overlapping candidate rectangles.
        if len(truth) and len(b):
            best=m.argmax(1)
            for j in range(len(truth)):
                q=np.flatnonzero((best==j)&(target>=.25))
                if len(q):
                    sort=q[np.argsort(target[q])[::-1]]
                    hi=sort[:min(32,len(sort))];rest=sort[len(hi):]
                    selected.extend(hi);selected.extend(rng.choice(rest,min(24,len(rest)),replace=False))
        neg=np.flatnonzero(target<.25)
        # Explicit rejected crops supply hard editorial negatives; also prioritize
        # candidates the currently deployed gate considers plausible.
        hard=np.empty(0,int)
        if len(neg):
            rej=np.asarray(p.get('rejected',[]),float).reshape(-1,4)
            if len(rej):
                mm=iou_matrix(b[neg],rej).max(1)
                hard=neg[np.argsort(mm)[::-1][:min(350,int(np.count_nonzero(mm>=.25)))]]
            gatefile=str(Path(current).with_name('ad_gate_v5.txt'))
            if gatefile not in _GATES:_GATES[gatefile]=Booster(model_file=gatefile)
            cheap=page.features(bs,cheap=True)
            q=_GATES[gatefile].predict(cheap,num_threads=1)
            ranked=neg[np.argsort(q[neg])[::-1][:min(550,len(neg))]]
            background=rng.choice(neg,min(650,len(neg)),replace=False)
            selected=np.unique(np.r_[np.asarray(selected,dtype=int),hard,ranked,background])
        else:selected=np.unique(np.asarray(selected,dtype=int))
        # Bounded samples keep the model trainable on ordinary laptops.
        x=page.features([bs[i] for i in selected]) if len(selected) else np.empty((0,287),np.float32)
        np.savez_compressed(dst,x=x,y=target[selected],coverage=coverage)
    else:
        # Calibration keeps every real inference proposal and the same Deep-mode
        # rescue boxes. Held-out PDFs are never read during model fitting/tuning.
        f=page.features(bs) if bs else np.empty((0,287),np.float32)
        rescue=stack_boxes(page);rb=normalized(rescue,rgb.shape);rf=page.features(rescue) if rescue else np.empty((0,287),np.float32)
        np.savez_compressed(dst,x=f,boxes=b,rescue_x=rf,rescue_boxes=rb,coverage=coverage)
    return len(bs)

def eval_runtime(model,pages):
    det=Detector(model,device='CPU',mode='Deep');a=np.zeros(3,int);b=np.zeros(3,int)
    for p in pages:
        with fitz.open(p['pdf']) as d:
            pg=d[p['page']-1];rgb=render(pg,1700);nat=extract(pg)
            boxes=normalized(det.predict(rgb,'Deep',nat),rgb.shape)
        a+=match(boxes,p['ads'],[],.5);b+=match(boxes,p['ads'],[],.75)
    return {'iou50':metrics(a),'iou75':metrics(b),'pages':len(pages),'pdfs':len({p['doc'] for p in pages})}

def perform(pages,cache,dest,workers=3,current=DEFAULT_MODEL):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);pages=split_docs(pages)
    groups={s:[p for p in pages if p['split']==s] for s in ('train','calibration','holdout')}
    print('Page split: '+', '.join(f'{s}: {len(g)} ({len({p["doc"] for p in g})} PDFs)' for s,g in groups.items()),flush=True)
    work=groups['train']+groups['calibration']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(prep_private,[(p,str(cache),str(current)) for p in work]),1):
            print(f'Preparing training examples {i}/{len(work)}',flush=True)
    # Bound in-memory training arrays before aggregation, not after loading
    # the whole corpus. Keep seed diversity and stratify each page's budget.
    with np.load(MODELS/'ad_v5_seed.npz',allow_pickle=False) as seed:
        sx=seed['x'].astype(np.float32,copy=False);sy=seed['y'].astype(np.float32,copy=False)
    rng=np.random.default_rng(19)
    def sample(x,y,limit):
        if len(y)<=limit:return x,y
        pos=np.flatnonzero(y>=.25);neg=np.flatnonzero(y<.25)
        npos=min(len(pos),max(limit//2,limit-len(neg)))
        ix=np.r_[rng.choice(pos,npos,replace=False),rng.choice(neg,min(len(neg),limit-npos),replace=False)]
        return x[ix],y[ix]
    sx,sy=sample(sx,sy,min(60000,len(sy)));seed_n=len(sy)
    cap=200000;remaining=cap-seed_n;count=len(groups['train']);cov=[]
    X=np.empty((cap,287),np.float32);y=np.empty(cap,np.float32)
    X[:seed_n]=sx;y[:seed_n]=sy;used=seed_n
    for i,p in enumerate(groups['train']):
        with np.load(cache/f'{p["id"]:04d}.npz',allow_pickle=False) as d:
            cov.extend(d['coverage'])
            limit=remaining//(count-i)
            a,b=sample(d['x'],d['y'],limit)
            X[used:used+len(b)]=a;y[used:used+len(b)]=b;used+=len(b);remaining-=len(b)
    X=X[:used];y=y[:used];weight=np.r_[np.full(seed_n,.65),np.full(used-seed_n,2.)]
    base_config=json.loads((MODELS/'ad_v5_config.json').read_text());mix=base_config['mix']
    oldr=Booster(model_file=str(BASE_MODEL));oldc=Booster(model_file=str(MODELS/'ad_classifier_v5.txt'))
    kw=dict(n_estimators=90,num_leaves=23,learning_rate=.035,subsample=.85,subsample_freq=1,colsample_bytree=.80,min_child_samples=30,reg_lambda=4,verbosity=-1,n_jobs=workers,random_state=91)
    print('Training on local cumulative labels and base seed features...',flush=True)
    r=LGBMRegressor(**kw);c=LGBMClassifier(**kw)
    r.fit(X,y**1.5,init_model=oldr,sample_weight=weight*np.where(y>=.5,3,np.where(y>=.2,1.5,.65)))
    c.fit(X,y>=.5,init_model=oldc,sample_weight=weight*np.where(y>=.7,4,np.where(y>=.5,2.2,np.where(y>=.2,1.3,.65))))
    def score(x):
        return (1-mix)*r.booster_.predict(x,num_threads=workers)+mix*c.booster_.predict(x,num_threads=workers) if len(x) else np.empty(0)
    cols=gate_columns();teacher=score(X)
    g=LGBMRegressor(n_estimators=80,num_leaves=23,learning_rate=.08,min_child_samples=30,n_jobs=workers,verbosity=-1,random_state=123)
    g.fit(X[:,cols],teacher,sample_weight=weight*np.where(teacher>=.35,5,1))
    preds=[];cal_cov=[]
    for p in groups['calibration']:
        with np.load(cache/f'{p["id"]:04d}.npz',allow_pickle=False) as d:
            x=d['x'];b=d['boxes'];rb=d['rescue_boxes'];ss=score(d['rescue_x']);cal_cov.extend(d['coverage'])
            q=g.predict(x[:,cols],num_threads=workers) if len(x) else np.empty(0)
            preds.append((p,b,score(x),q,rb,ss))
    print('Calibrating thresholds using Deep-mode selection...',flush=True)
    options=[]
    for t in np.arange(.25,.76,.04):
        # Keep all calibration proposals above the chosen score threshold.
        eligible=[q[s>=t].min() for _,_,s,q,_,_ in preds if np.any(s>=t)]
        gate=max(-.1,min(.7,float(min(eligible)-.03+.10))) if eligible else -.1
        for ov in (.35,.5,.65):
            total=np.zeros(3,int);strict=np.zeros(3,int)
            for p,b,s,q,rb,ss in preds:
                k=q>=gate-.10;i,j=select(b[k],s[k],t,ov,rb,ss);chosen=np.concatenate([b[k][i],rb[j]])
                total+=match(chosen,p['ads'],[],.5);strict+=match(chosen,p['ads'],[],.75)
            m=metrics(total);st=metrics(strict);obj=m['f1']*.75+st['f1']*.25
            options.append((obj,m['recall'],float(t+.10),ov,gate,m,st))
    options.sort(reverse=True,key=lambda z:z[:2]);_,_,t,overlap,gate,cal,cal_strict=options[0]
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    config={'mix':mix,'threshold':t,'overlap':overlap,'gate':gate,'calibration':cal,'calibration_iou75':cal_strict,'train_proposal_recall50':float(np.mean(np.asarray(cov)>=.5)) if cov else 0.,'calibration_proposal_recall50':float(np.mean(np.asarray(cal_cov)>=.5)) if cal_cov else 0.,'note':'Thresholds tuned on calibration PDFs. Promotion tested on different held-out PDFs. Verify on a new unseen day.'}
    r.booster_.save_model(str(dest/'ad_quality_v5.txt'));c.booster_.save_model(str(dest/'ad_classifier_v5.txt'));g.booster_.save_model(str(dest/'ad_gate_v5.txt'))
    (dest/'ad_v5_config.json').write_text(json.dumps(config,indent=2))
    print('Testing current and candidate model on untouched held-out PDFs (actual Deep pipeline)...',flush=True)
    base=eval_runtime(current,groups['holdout']);new=eval_runtime(dest/'ad_quality_v5.txt',groups['holdout'])
    config.update({'current_holdout':base,'candidate_holdout':new,'split':{s:{'pages':len(v),'pdfs':len({p['doc'] for p in v})} for s,v in groups.items()}})
    (dest/'ad_v5_config.json').write_text(json.dumps(config,indent=2))
    print('CURRENT:',json.dumps(base,indent=2),'\nCANDIDATE:',json.dumps(new,indent=2),flush=True)
    a,b=base['iou50'],new['iou50'];sa,sb=base['iou75'],new['iou75']
    promote=b['f1']>a['f1'] and b['recall']>=a['recall'] and b['precision']>=a['precision']-.02 and sb['tp']>=sa['tp']
    config['promotion_passed']=promote
    (dest/'ad_v5_config.json').write_text(json.dumps(config,indent=2))
    return config,promote

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--no-apply',action='store_true');args=p.parse_args()
    if not (MODELS/'ad_v5_seed.npz').is_file():
        print('Private seed features are not included in the public repository. Restore an authorized compatible models/ad_v5_seed.npz before training.',file=sys.stderr)
        return 1
    with FileLock(lock_path(),'Close VM AdExtract and any other private training window before training.'):
        pages=source_pages();print('Saved private training library:',json.dumps(stats()),flush=True)
        work=root()/'training_runs';work.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='fit-',dir=work) as t:
            candidate=Path(t)/'model';conf,ok=perform(pages,Path(t)/'cache',candidate,max(1,min(4,worker_capacity(),args.workers)))
            report=work/f'validation_{time.strftime("%Y%m%d_%H%M%S")}.json'
            report.write_text(json.dumps(conf,indent=2));(work/'latest_validation.json').write_text(json.dumps(conf,indent=2))
            if not ok:print('Candidate did not improve the held-out promotion criteria. Current model remains unchanged.');return 0
            if args.no_apply:return 0
            if input('Held-out comparison improved. Apply this model for future launches? [y/N]: ').strip().lower()!='y':
                print('Current model remains unchanged.');return 0
            private=MODELS/'private';new=MODELS/('private_next_'+str(time.time_ns()));shutil.copytree(candidate,new)
            backup=MODELS/('private_backup_'+str(time.time_ns()))
            if private.exists():private.rename(backup)
            try:new.rename(private)
            except Exception:
                if backup.exists():backup.rename(private)
                raise
            print('Private model installed. Restart VM AdExtract. Test on completely new newspapers before claiming target accuracy.')
    return 0
if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:raise SystemExit(main())
    except Exception as e:print('Training stopped safely:',e,flush=True);raise SystemExit(1)
