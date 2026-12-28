import sys,json,pathlib,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from vm_adextract.tree_model import Forest,choose
from vm_adextract.regions import iou_matrix
P=pathlib.Path
def export(booster):
    f=[];th=[];left=[];right=[];value=[];roots=[]
    def node(d):
        i=len(f);f.append(-1);th.append(0.);left.append(-1);right.append(-1);value.append(0.)
        if 'leaf_value' in d:value[i]=d['leaf_value']
        else:
            f[i]=d['split_feature'];th[i]=float(d['threshold']);left[i]=node(d['left_child']);right[i]=node(d['right_child'])
        return i
    for t in booster.dump_model()['tree_info']:roots.append(node(t['tree_structure']))
    return dict(feature=np.array(f,np.int16),threshold=np.array(th,np.float32),left=np.array(left,np.int32),right=np.array(right,np.int32),value=np.array(value,np.float32),roots=np.array(roots,np.int32))
def match(pred,truth,ignore,threshold=.5):
    iou=iou_matrix(pred,truth)
    matchedp=set();matchedt=set()
    for k in np.argsort(iou.ravel())[::-1]:
        i,j=np.unravel_index(k,iou.shape)
        if iou[i,j]<threshold:break
        if i not in matchedp and j not in matchedt:matchedp.add(i);matchedt.add(j)
    ignore=np.asarray(ignore,float).reshape(-1,4);pred=np.asarray(pred,float).reshape(-1,4)
    ignored=set()
    if len(pred) and len(ignore):
        inter=np.maximum(0,np.minimum(pred[:,None,:2]+pred[:,None,2:],ignore[None,:,:2]+ignore[None,:,2:])-np.maximum(pred[:,None,:2],ignore[None,:,:2])).prod(2)
        ignored=set(np.flatnonzero((inter/np.maximum(1e-9,pred[:,None,2:].prod(2))).max(1)>.5))-matchedp
    return np.array([len(matchedp),len(pred)-len(matchedp)-len(ignored),len(truth)-len(matchedt)])
def metrics(a):
    t,f,n=map(int,a);p=t/max(1,t+f);r=t/max(1,t+n)
    return dict(tp=t,fp=f,fn=n,precision=round(p,4),recall=round(r,4),f1=round(2*p*r/max(1e-9,p+r),4))
def main():
    from lightgbm import LGBMRegressor
    ann,cache,out=sys.argv[1:4];pages=json.loads(P(ann).read_text())
    train=[np.load(P(cache)/f'{p["id"]:03d}.npz') for p in pages if p['split']=='train']
    X=np.concatenate([a['fs'][~a['ignored']] for a in train]);y=np.concatenate([a['iou'][~a['ignored']] for a in train])
    # Downweight easy negatives; emphasize near-miss and true complete crops.
    weight=np.where(y>.65,3.,np.where(y>.25,1.4,.25))
    reg=LGBMRegressor(n_estimators=230,num_leaves=31,learning_rate=.045,subsample=.88,subsample_freq=1,colsample_bytree=.8,min_child_samples=35,reg_lambda=2,verbosity=-1,n_jobs=4,random_state=42)
    reg.fit(X,y**1.5,sample_weight=weight)
    model=export(reg.booster_)
    forest=Forest(model)
    print('export max difference',np.max(np.abs(forest.predict(X[:300])-reg.predict(X[:300]))),flush=True)
    val=[]
    for p in pages:
        if p['split']!='val':continue
        with np.load(P(cache)/f'{p["id"]:03d}.npz') as a:
            val.append((p,a['boxes'],forest.predict(a['fs'])))
    options=[]
    for t in np.arange(.20,.79,.025):
        for overlap in (.35,.48,.65,.8):
            m=metrics(sum((match(bs[choose(bs,s,t,overlap)],p['ads'],p['ignore']) for p,bs,s in val),np.zeros(3,int)))
            options.append((m['f1'],float(t),overlap,m))
    options.sort(reverse=True,key=lambda v:v[0]); print('top options',options[:12],flush=True)
    best=options[0];model['balanced']=np.array(best[1]);model['suppression']=np.array(best[2]);model['fast']=np.array(min(.9,best[1]+.08));model['deep']=np.array(max(.10,best[1]-.12))
    np.savez_compressed(out,**model)
    print('selected',best,flush=True)
if __name__=='__main__':main()
