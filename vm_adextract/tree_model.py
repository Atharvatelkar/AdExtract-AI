"""Tiny offline evaluator for exported LightGBM trees (no pickle, ML service or runtime)."""
import numpy as np
class Forest:
    def __init__(self,data):
        self.feature=data['feature'];self.threshold=data['threshold'];self.left=data['left'];self.right=data['right'];self.value=data['value'];self.roots=data['roots']
    def predict(self,fs):
        rows=np.arange(len(fs));out=np.zeros(len(fs),np.float32)
        for root in self.roots:
            nodes=np.full(len(fs),root,np.int32)
            for _ in range(32):
                f=self.feature[nodes];active=f>=0
                if not active.any():break
                idx=rows[active];n=nodes[active]
                nodes[active]=np.where(fs[idx,f[active]]<=self.threshold[n],self.left[n],self.right[n])
            out+=self.value[nodes]
        return out
def choose(boxes,scores,threshold=.45,overlap_limit=.48):
    # One physical crop per region. Rank by complete-region quality, not area alone.
    if not len(boxes):return np.empty(0,dtype=int)
    a=np.asarray(boxes);areas=a[:,2]*a[:,3];idx=np.flatnonzero(scores>=threshold)
    idx=idx[np.argsort(scores[idx])[::-1]]
    result=[]
    while len(idx):
        j=idx[0];result.append(j);rest=idx[1:]
        if not len(rest):break
        inter=np.maximum(0,np.minimum(a[j,:2]+a[j,2:],a[rest,:2]+a[rest,2:])-np.maximum(a[j,:2],a[rest,:2])).prod(1)
        ratio=inter/np.maximum(1e-9,np.minimum(areas[j],areas[rest]))
        idx=rest[ratio<overlap_limit]
    return np.asarray(result,dtype=int)
