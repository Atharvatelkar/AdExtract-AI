"""Local, OCR-free page layout search and contextual region descriptors."""
import cv2
import numpy as np
from .legacy_detect import Box, proposals as legacy_proposals, overlap
SOURCES=('frame','color','block','strip','full','grid','xy','panel','trim')
def runs(mask):
    a=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return list(zip(a[::2],a[1::2]))
def layout_image(rgb):
    H,W=rgb.shape[:2]; s=min(1,1050/max(H,W))
    return cv2.resize(rgb,(round(W*s),round(H*s)),interpolation=cv2.INTER_AREA) if s<1 else rgb
def candidates(rgb,mode='Balanced'):
    H,W=rgb.shape[:2]; g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mark=(g<222).astype(np.uint8)
    ink=(g<170).astype(np.uint8)
    # Extract connected long strokes and whitespace. Color backgrounds count as ink.
    hx=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(12,W//34)),np.uint8))
    vx=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((max(12,H//46),1),np.uint8))
    boxes=[]; seen=set()
    minw=max(17,W*.032); minh=max(12,H*.012); mina=W*H*.0008
    def add(x1,y1,x2,y2,source):
        x1=max(0,int(x1)); y1=max(0,int(y1)); x2=min(W,int(x2)); y2=min(H,int(y2)); w=x2-x1;h=y2-y1
        if w<minw or h<minh or w*h<mina or w/h>22 or h/w>25:return
        # quantized key avoids unbounded duplicate generation
        key=tuple(round(v/3) for v in (x1,y1,x2,y2))
        if key in seen:return
        seen.add(key);boxes.append(Box(x1,y1,w,h,source=source))
    # Original frame and color detection at working resolution.
    for b in legacy_proposals(rgb,mode):
        add(*b.xyxy,b.source)
    def edges(m,axis):
        if axis==0:
            return [(x,y+h//2,x+w) for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0] for x,y,w,h in [cv2.boundingRect(c)] if w>minw and h<H*.025]
        return [(y,x+w//2,y+h) for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0] for x,y,w,h in [cv2.boundingRect(c)] if h>minh and w<W*.025]
    hs=edges(hx,0);vs=edges(vx,1)
    # Strong column gaps outside the printed area and page-wide layout gutters.
    xd=mark.mean(axis=0); yd=mark.mean(axis=1)
    xp=np.flatnonzero(xd>.012);yp=np.flatnonzero(yd>.012)
    if not len(xp) or not len(yp):return boxes
    l,r=int(xp[0]),int(xp[-1]+1);t,b=int(yp[0]),int(yp[-1]+1)
    add(l,t,r,b,'trim')
    # Multiscale component joining yields both small notices and large ad panels.
    for kx,ky in [(W*.004,H*.002),(W*.009,H*.006),(W*.018,H*.013),(W*.035,H*.022)]:
        kern=np.ones((max(2,int(ky)),max(2,int(kx))),np.uint8)
        joined=cv2.morphologyEx(mark,cv2.MORPH_CLOSE,kern)
        joined=cv2.dilate(joined,np.ones((3,3),np.uint8))
        for c in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(c)
            if w*h>=mina*1.4 and w*h<W*H*.96 and cv2.contourArea(c)>w*h*.13:
                add(x,y,x+w,y+h,'panel')
    # Recursive local XY partitions by long gutters; split a page into rectangular blocks.
    def cut(x1,y1,x2,y2,depth=0):
        w=x2-x1;h=y2-y1
        if w<minw or h<minh or depth>7:return
        p=mark[y1:y2,x1:x2]; cols=p.mean(axis=0);rows=p.mean(axis=1)
        xs=np.flatnonzero(cols>.012);ys=np.flatnonzero(rows>.012)
        if not len(xs) or not len(ys):return
        a,c=x1+xs[0],x1+xs[-1]+1;d,e=y1+ys[0],y1+ys[-1]+1
        add(a,d,c,e,'xy')
        opts=[]
        for axis,arr,offset,size,global_,minsize in [(0,cols,x1,w,W,minw),(1,rows,y1,h,H,minh)]:
            for u,v in runs(arr<.017):
                if u<minsize or size-v<minsize or v-u<max(2,global_*.0025):continue
                opts.append(((v-u)/global_*(1+min(u,size-v)/size),axis,offset+(u+v)//2))
        if not opts:return
        _,ax,pt=max(opts)
        if ax==0:cut(x1,y1,pt,y2,depth+1);cut(pt,y1,x2,y2,depth+1)
        else:cut(x1,y1,x2,pt,depth+1);cut(x1,pt,x2,y2,depth+1)
    cut(l,t,r,b)
    # Candidate column spans: common page-wide gutters, long line endpoints, and vertical strokes.
    spans={(l,r)}
    gutters=[l,r]
    for a,z in runs(xd<.035):
        if z-a>=2 and l+minw<a<r-minw:gutters.append((a+z)//2)
    # Cluster nearby endpoints from horizontal separator lines.
    hist=np.zeros(W+1,np.float32)
    for a,y,z in hs:
        if z-a>W*.07:hist[a]+=z-a;hist[min(W,z)]+=z-a
    for a,x,z in vs:hist[x]+=min(z-a,H*.5)*.9
    hist=cv2.GaussianBlur(hist.reshape(1,-1),(9,1),0).ravel()
    for x in np.argsort(hist)[::-1]:
        if hist[x]<W*.14:break
        if l<x<r and all(abs(x-k)>W*.035 for k in gutters):gutters.append(int(x))
        if len(gutters)>=13:break
    gutters=sorted(set(gutters))
    for i,a in enumerate(gutters[:-1]):
        for z in gutters[i+1:i+5]:
            if z-a>=minw:spans.add((a,z))
    for a,y,z in sorted(hs,key=lambda k:k[2]-k[0],reverse=True)[:45]:
        if all(abs(a-c)+abs(z-d)>W*.018 for c,d in spans):spans.add((a,z))
    # Within each span, pair separators and whitespace around blocks, not every word.
    for a,z in spans:
        width=z-a
        if width<minw:continue
        ro=mark[:,a:z].mean(axis=1)
        hr=hx[:,a:z].mean(axis=1)
        rowedges=[(t,1.),(b,1.)]
        for u,v in runs(ro<.025):
            if v-u>=max(2,H*.0024) and t<=u<b:
                rowedges.append(((u+v)//2,min(1.,(v-u)/7)))
        for u,v in runs(hr>.68):
            if t<=u<b:rowedges.append(((u+v)//2,.95))
        selected=[]
        for y,q in sorted(rowedges,key=lambda q:-q[1]):
            if all(abs(y-v)>H*.009 for v in selected):selected.append(y)
            if len(selected)>=18:break
        selected=sorted(selected)
        for i,u in enumerate(selected[:-1]):
            for v in selected[i+1:i+4]:
                if v-u<minh or (v-u)*width<mina:continue
                # For small intervals require a meaningful block, not sparse area.
                p=mark[u:v,a:z]
                if not p.size or p.mean()<.025:continue
                cols=p.mean(axis=0);rows=p.mean(axis=1)
                xx=np.flatnonzero(cols>.018);yy=np.flatnonzero(rows>.018)
                if len(xx) and len(yy):
                    if len(xx)>.65*width and len(yy)>.30*(v-u):
                        add(a+xx[0],u+yy[0],a+xx[-1]+1,u+yy[-1]+1,'grid')
        # footer/header block and full column, especially borderless advertisements.
        for u in selected:
            for v in (b,):
                if b-u<H*.55 and b-u>H*.035:
                    add(a,u,z,v,'strip')
            if H*.025<u-t<H*.23:add(a,t,z,u,'strip')
        if width>W*.45:add(a,t,z,b,'grid')
    return boxes

def image_transforms(rgb,backend=False):
    if backend=='CUDA':
        source=cv2.cuda_GpuMat();source.upload(rgb)
        gray=cv2.cuda.cvtColor(source,cv2.COLOR_RGB2GRAY);hsv=cv2.cuda.cvtColor(source,cv2.COLOR_RGB2HSV)
        edge=cv2.cuda.createCannyEdgeDetector(60,140).detect(gray)
        return gray.download(),hsv.download(),edge.download()
    if backend=='OpenCL':
        source=cv2.UMat(rgb);gray=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
        return gray.get(),cv2.cvtColor(source,cv2.COLOR_RGB2HSV).get(),cv2.Canny(gray,60,140).get()
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return gray,cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),cv2.Canny(gray,60,140)

class Descriptor:
    def __init__(self,rgb,accelerated=False):
        self.rgb=rgb;self.H,self.W=rgb.shape[:2]
        try:self.gray,hsv,edge=image_transforms(rgb,accelerated)
        except Exception:self.gray,hsv,edge=image_transforms(rgb,False)
        self.sat=hsv[:,:,1];self.dark=(self.gray<175).astype(np.float32);self.mark=(self.gray<225).astype(np.float32)
        self.color=(self.sat>45).astype(np.float32);self.edge=(edge>0).astype(np.float32)
        self.maps=[self.dark,self.mark,self.color,self.edge]
        self.ii=[cv2.integral(m,sdepth=cv2.CV_64F) for m in self.maps]
    def batch(self,boxes,context_only=False):
        # Integral-image features including both interior and exterior bands.
        H,W=self.H,self.W
        a=np.array([[b.x,b.y,b.x+b.w,b.y+b.h] for b in boxes],dtype=np.int32)
        if not len(a):return np.empty((0,0),np.float32)
        x,y,X,Y=a.T;w=X-x;h=Y-y
        def mean(ii,l,t,r,b):
            l=np.clip(l,0,W);r=np.clip(r,0,W);t=np.clip(t,0,H);b=np.clip(b,0,H)
            return (ii[b,r]-ii[t,r]-ii[b,l]+ii[t,l])/np.maximum(1,(r-l)*(b-t))
        fs=[w/W,h/H,w*h/(W*H),x/W,y/H,(W-X)/W,(H-Y)/H,np.log(w/h)]
        for s in SOURCES:fs.append(np.array([b.source==s for b in boxes],dtype=float))
        for ii in self.ii:
            fs.append(mean(ii,x,y,X,Y))
            for gy in range(4):
                for gx in range(4):
                    fs.append(mean(ii,x+w*gx//4,y+h*gy//4,x+w*(gx+1)//4,y+h*(gy+1)//4))
            for k in (.035,.10):
                wx=np.maximum(2,(w*k).astype(int));hy=np.maximum(2,(h*k).astype(int))
                fs.extend([mean(ii,x,y,X,y+hy),mean(ii,x,Y-hy,X,Y),mean(ii,x,y,x+wx,Y),mean(ii,X-wx,y,X,Y),
                           mean(ii,x,y-hy,X,y),mean(ii,x,Y,X,Y+hy),mean(ii,x-wx,y,x,Y),mean(ii,X,y,X+wx,Y)])
        if context_only:return np.column_stack(fs).astype(np.float32)
        # Texture/line regularity and edge closure. Page-size normalized, independent of language.
        extra=[]
        for l,t,r,b in a:
            p=cv2.resize(self.gray[t:b,l:r],(48,48),interpolation=cv2.INTER_AREA)
            s=cv2.resize(self.sat[t:b,l:r],(48,48),interpolation=cv2.INTER_AREA)
            d=(p<190);m=(p<225)
            row=d.mean(axis=1);col=d.mean(axis=0)
            rd=m.mean(axis=1);cd=m.mean(axis=0)
            vals=[p.std()/128,s.mean()/255,s.std()/128,(p>238).mean(),(p<80).mean()]
            for q in (row,col,rd,cd):
                vals += [q.std(),q.min(),q.max(),(q<.04).mean(),(q>.65).mean(),np.abs(np.diff(q)).mean()]
            vals += [d[:3].any(axis=0).mean(),d[-3:].any(axis=0).mean(),d[:,:3].any(axis=1).mean(),d[:,-3:].any(axis=1).mean()]
            extra.append(vals)
        return np.column_stack([*fs,np.array(extra)]).astype(np.float32)

def iou_matrix(boxes,truth):
    a=np.asarray(boxes,dtype=float).reshape(-1,4);b=np.asarray(truth,dtype=float).reshape(-1,4)
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    r=np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:])
    l=np.maximum(a[:,None,:2],b[None,:,:2])
    inter=np.maximum(0,r-l).prod(axis=2)
    return inter/np.maximum(1e-10,a[:,None,2:].prod(axis=2)+b[None,:,2:].prod(axis=2)-inter)
def normalized(boxes,shape):
    H,W=shape[:2]
    return np.asarray([[b.x/W,b.y/H,b.w/W,b.h/H] for b in boxes],dtype=float).reshape(-1,4)
