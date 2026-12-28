"""High-precision structural rescue for columns of stacked, dark-headed notices.

A rescue requires several adjacent columns with repeated solid headers and
independent boundaries. It does not assume a publisher, page number or fixed
column count. It deliberately avoids generic newspaper article columns.
"""
import numpy as np
from collections import defaultdict
from .regions import Box
def boxes(page):
    H,W=page.H,page.W
    if not page.grid_heads:return []
    groups=defaultdict(list)
    for x,y,r,b in page.grid_heads:
        if (r-x)/W>.19 or (r-x)/W<.06:continue
        groups[(int(x),int(r))].append((int(y),int(b)))
    # Form adjacent heading strips from broken white-on-black lettering.
    stacks=[]
    for (x,r),heads in groups.items():
        heads=sorted(set(heads));merged=[]
        for y,b in heads:
            if merged and y-merged[-1][1]<=max(5,H*.006):
                merged[-1][1]=max(b,merged[-1][1])
            else:merged.append([y,b])
        strong=[]
        for y,b in merged:
            if y<H*.055 or b-y<max(5,H*.006) or b-y>H*.06:continue
            # Solid dark interior, not individual glyphs or a thin article separator.
            region=page.dark[y:b,x:r]
            d=region.mean()
            row=region.mean(1)
            if d>=.40 and (row>.45).sum()>=max(4,(b-y)*.33):
                strong.append((y,b,float(d)))
        if len(strong)<3:continue
        # Consecutive short-to-medium rectangular text/notice blocks; don't cross
        # an obvious large page break or use the masthead rectangle.
        candidates=[]
        for i,(y,b,d) in enumerate(strong):
            next_head=strong[i+1][0] if i+1<len(strong) else None
            if next_head is None:continue
            if next_head-y<H*.028 or next_head-y>H*.34:continue
            # Require body ink and narrow column boundaries that are nearly vertical.
            mid=page.mark[b:next_head,x:r]
            if not mid.size or not .035<mid.mean()<.70:continue
            # Extract borders along both sides (dark vertical rule or white gutter).
            k=max(2,round(W*.004))
            side=[]
            for q in (x,r):
                col=page.mark[b:next_head,max(0,q-k):min(W,q+k+1)]
                mask=page.ver[b:next_head,max(0,q-k):min(W,q+k+1)]
                side.append(max(float((col.mean(0)<.10).any()),float(mask.max(1).mean()) if mask.size else 0.) if col.size else 0.)
            if min(side)<.13:continue
            candidates.append((x,y,r,next_head))
        if len(candidates)>=2:stacks.append((x,r,candidates))
    # Require at least 3 neighboring narrow stacks with many independent notice
    # blocks. Overlapping alternative grid hypotheses are suppressed.
    if len(stacks)<3:return []
    best=[]
    for x,r,cs in stacks:
        chain=[(x,r,cs)]
        for l,R,cs2 in sorted(stacks,key=lambda z:z[0]):
            if abs(l-r)<W*.035 and l>=x+W*.03:r=R;chain.append((l,R,cs2))
        if len(chain)>len(best):best=chain
    if len(best)<3 or sum(len(c) for _,_,c in best)<7:return []
    result=[]
    for x,r,cs in best:
        for L,T,R,B in cs:
            result.append(Box(L,T,R-L,B-T,score=.71,source='banner'))
    return result
