"""Shared production and local-calibration crop selection."""
import numpy as np
from .tree_model import choose
def select(boxes,scores,threshold,overlap,rescue_boxes=None,rescue_scores=None):
    # boxes are normalized xywh, scores are uncalibrated ranking values.
    a=np.asarray(boxes,dtype=float).reshape(-1,4);s=np.asarray(scores)
    chosen=choose(a,s,max(.12,threshold),overlap)
    b=np.asarray(rescue_boxes if rescue_boxes is not None else [],dtype=float).reshape(-1,4)
    q=np.asarray(rescue_scores if rescue_scores is not None else [],dtype=float)
    extra=np.empty(0,dtype=int)
    if len(b) and np.count_nonzero(q>=.18)>=7 and np.median(q)>=.18:
        extra=np.flatnonzero(q>=.13)
        if len(chosen) and len(extra):
            p=a[chosen];r=b[extra]
            inter=np.maximum(0,np.minimum(p[:,None,:2]+p[:,None,2:],r[None,:,:2]+r[None,:,2:])-np.maximum(p[:,None,:2],r[None,:,:2])).prod(2)
            den=np.minimum(p[:,None,2:].prod(2),r[None,:,2:].prod(2))
            chosen=chosen[~(inter/np.maximum(1e-12,den)>.45).any(1)]
    return chosen,extra
