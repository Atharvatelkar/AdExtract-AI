"""High-resolution rectangular layout search and cheap vectorized region descriptors.
No OCR or publisher-specific rules are required."""
import cv2,numpy as np
from .regions import Box, normalized, iou_matrix, image_transforms

SOURCES=('frame','space','component','split','strip','full','native','banner')
def runs(mask):
    a=np.flatnonzero(np.diff(np.r_[False,mask,False]));return list(zip(a[::2],a[1::2]))
def image(rgb,long=1320):
    H,W=rgb.shape[:2];s=min(1,long/max(H,W))
    return rgb if s==1 else cv2.resize(rgb,(round(W*s),round(H*s)),interpolation=cv2.INTER_AREA)
class Page:
    def __init__(self,rgb,native=None,accelerated=False):
        self.rgb=rgb;self.H,self.W=H,W=rgb.shape[:2]
        if accelerated:
            try:gray,hsv,_=image_transforms(rgb,accelerated)
            except Exception:gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        else:
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        self.g=gray;self.mark=(gray<228).astype(np.uint8);self.dark=(gray<160).astype(np.uint8)
        self.chroma=(hsv[:,:,1]>44).astype(np.uint8)
        self.edge=(cv2.Canny(gray,65,155)>0).astype(np.uint8)
        # Close tiny breaks in rules first. Opening on multiple scales avoids short glyph strokes.
        ink=(gray<195).astype(np.uint8)
        hor=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
        ver=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((5,1),np.uint8))
        self.hor=cv2.morphologyEx(hor,cv2.MORPH_OPEN,np.ones((1,max(18,W//46)),np.uint8))
        self.ver=cv2.morphologyEx(ver,cv2.MORPH_OPEN,np.ones((max(18,H//65),1),np.uint8))
        self.hlong=cv2.morphologyEx(hor,cv2.MORPH_OPEN,np.ones((1,max(25,W//19)),np.uint8))
        self.vlong=cv2.morphologyEx(ver,cv2.MORPH_OPEN,np.ones((max(25,H//29),1),np.uint8))
        text=cv2.morphologyEx(self.mark,cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))
        self.text=cv2.morphologyEx(text,cv2.MORPH_OPEN,np.ones((1,max(20,W//30)),np.uint8))
        self.native=native or {}
        # Solid dark headings (white-on-black or colored label) provide strong boundaries
        # for stacked classified ads. Preserve actual narrow column breaks.
        dark=(gray<120).astype(np.uint8)
        bars=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
        bars=cv2.morphologyEx(bars,cv2.MORPH_OPEN,np.ones((1,max(19,W//38)),np.uint8))
        self.banner=cv2.morphologyEx(bars,cv2.MORPH_OPEN,np.ones((3,1),np.uint8))
        self.maps=[self.mark,self.dark,self.chroma,self.edge,self.hor,self.ver,self.hlong,self.vlong,self.text,self.banner]
        self.ii=[cv2.integral(x,sdepth=cv2.CV_32S) for x in self.maps]
        self.boxes=[];self.seen=set()
        self.minw=max(17,W*.025);self.minh=max(13,H*.009);self.mina=W*H*.00055
        self.hs=self.segments(self.hor,False)
        self.vs=self.segments(self.ver,True)
        self.frameboxes=[];self.banners=[];self.grid_heads=[]
        self.frame_center=np.zeros((H,W),np.uint16)
    def segments(self,m,vertical):
        H,W=self.H,self.W
        m=m.T if vertical else m
        out=[]
        for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(c)
            if w< (self.minh if vertical else self.minw) or h>max(16,(W if vertical else H)*.012) or w<3*h:continue
            out.append((x,y+h//2,x+w))
        return sorted(out,key=lambda a:a[2]-a[0],reverse=True)[:300]
    def add(self,l,t,r,b,src):
        H,W=self.H,self.W
        l,t,r,b=max(0,int(l)),max(0,int(t)),min(W,int(r)),min(H,int(b))
        w,h=r-l,b-t
        if w<self.minw or h<self.minh or w*h<self.mina or w/h>24 or h/w>26:return
        key=tuple(round(v/3) for v in (l,t,r,b))
        if key in self.seen:return
        self.seen.add(key);self.boxes.append(Box(l,t,w,h,source=src))
        if src=='frame':
            self.frameboxes.append((l,t,r,b));self.frame_center[(t+b)//2,(l+r)//2]+=1
    def frames(self):
        # Find closed boxes even when nearby ads share rules. Pair actual line segments
        # rather than requiring an isolated contour. Four-side scores are checked vectorwise.
        H,W=self.H,self.W
        hs=np.asarray(self.hs,dtype=int).reshape(-1,3);vs=np.asarray(self.vs,dtype=int).reshape(-1,3)
        for seg,transpose in ((hs,False),(vs,True)):
            if len(seg)<2:continue
            a,k,b=seg.T;width=b-a
            mm=np.minimum(width[:,None],width[None,:])
            tol=np.maximum(5,mm*.075)
            valid=(np.abs(a[:,None]-a[None,:])<=tol)&(np.abs(b[:,None]-b[None,:])<=tol)&(np.abs(k[:,None]-k[None,:])>=(self.minw if transpose else self.minh))
            u,v=np.where(np.triu(valid,1))
            if len(u):
                l=np.minimum(a[u],a[v]);r=np.maximum(b[u],b[v]);t=np.minimum(k[u],k[v]);B=np.maximum(k[u],k[v])
                if transpose:l,t,r,B=t,l,B,r
                p=np.column_stack([l,t,r,B])
                # Need actual vertical/horizontal support. Max over a narrow band.
                q=self.four_sides(p)
                for x,y,X,Y in p[(q.min(1)>.22)&(q.mean(1)>.55)]:
                    self.add(x-2,y-2,X+2,Y+2,'frame')
        # Connected frames and internal cells (RETR_LIST finds enclosed regions).
        rules=cv2.dilate(self.hor|self.ver,np.ones((3,3),np.uint8))
        cc=cv2.findContours(rules,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cand=[]
        for c in cc:
            x,y,w,h=cv2.boundingRect(c)
            if w>=self.minw and h>=self.minh and w*h>=self.mina and cv2.contourArea(c)>.4*w*h:
                cand.append((x,y,x+w,y+h))
        if cand:
            a=np.asarray(cand);q=self.four_sides(a)
            for x,y,X,Y in a[(q.min(1)>.18)&(q.mean(1)>.48)]:
                self.add(x-1,y-1,X+1,Y+1,'frame')
    def four_sides(self,a):
        # Evaluate length coverage, not pixel density. Use a local dilation to bridge quantization.
        H,W=self.H,self.W
        l,t,r,b=np.asarray(a).T
        def band(m,axis,L,T,R,B):
            ii=cv2.integral(m,sdepth=cv2.CV_32S)
            L,T,R,B=np.clip(L,0,W),np.clip(T,0,H),np.clip(R,0,W),np.clip(B,0,H)
            return (ii[B,R]-ii[T,R]-ii[B,L]+ii[T,L])/np.maximum(1,(R-L)*(B-T))
        # Dilated masks turn a one-pixel rule into a wide response near the edge.
        if not hasattr(self,'hd'):
            self.hd=cv2.dilate(self.hor,np.ones((9,1),np.uint8));self.vd=cv2.dilate(self.ver,np.ones((1,9),np.uint8))
            self.hdi=cv2.integral(self.hd,sdepth=cv2.CV_32S);self.vdi=cv2.integral(self.vd,sdepth=cv2.CV_32S)
        def v(ii,L,T,R,B):
            L,T,R,B=np.clip(L,0,W),np.clip(T,0,H),np.clip(R,0,W),np.clip(B,0,H)
            return (ii[B,R]-ii[T,R]-ii[B,L]+ii[T,L])/np.maximum(1,(R-L)*(B-T))
        return np.column_stack([v(self.hdi,l,t-2,r,t+3),v(self.hdi,l,b-2,r,b+3),v(self.vdi,l-2,t,l+3,b),v(self.vdi,r-2,t,r+3,b)])
    def banner_proposals(self):
        H,W=self.H,self.W
        # Binary mask has only sustained horizontally dense bands; separate stacked
        # headers and isolate each column from the neighboring article.
        bs=[]
        for cnt in cv2.findContours(self.banner,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(cnt)
            if w>=W*.045 and h>=3 and h<=H*.06 and w>=h*2 and w*h>=W*H*.00018:
                if self.banner[y:y+h,x:x+w].mean()>.40:bs.append((x,y,x+w,y+h))
        self.banners=bs
        ii=self.ii[0];hi=self.ii[4];ba=self.ii[-1]
        for l,t,r,b in bs:
            w=r-l
            # Extend a heading outward to match nearby vertical frame rules.
            norm=lambda a,z:abs(a-z)
            left=[k for a,k,z in self.vs if a<t+H*.08 and z>t+10 and abs(k-l)<max(7,w*.12)]
            right=[k for a,k,z in self.vs if a<t+H*.08 and z>t+10 and abs(k-r)<max(7,w*.12)]
            spans={(l,r)}
            if left or right:spans.add((min(left,key=lambda k:abs(k-l)) if left else l,max(right,key=lambda k:-abs(k-r)) if right else r))
            # Some banner text is padded within the frame. A small expansion is another proposal.
            spans.add((max(0,l-3),min(W,r+3)))
            for a,z in spans:
                if z-a<self.minw:continue
                width=z-a
                ro=np.diff(ii[:,z]-ii[:,a])/width; hr=np.diff(hi[:,z]-hi[:,a])/width
                br=np.diff(ba[:,z]-ba[:,a])/width
                limit=min(H,t+int(H*.54))
                ends=[]
                # Neighboring header start is the strongest end for a stacked ad.
                for L,T,R,B in bs:
                    inter=max(0,min(z,R)-max(a,L))
                    if t+self.minh<T<=limit and inter>=.65*min(width,R-L) and inter>=.55*width:
                        ends.append((T,3.0))
                for q,e in runs(ro<.04):
                    if b+3<=q<limit and q-t>=self.minh:ends.append((q,min(1.9,(e-q)/4)))
                for q,e in runs(hr>.65):
                    if b+3<=q<limit and q-t>=self.minh:ends.append((e,1.8))
                # Column stops at the last occupied row; allow bottom strip.
                ys=np.flatnonzero(ro>.025)
                if len(ys) and t+self.minh<ys[-1]<limit:ends.append((ys[-1]+1,2.0))
                sel=[]
                # Always include nearest plausible rule/gap, then high-quality alternatives.
                for q,quality in sorted(ends,key=lambda p:(p[0]))[:8]+sorted(ends,key=lambda p:(-p[1],p[0]))[:12]:
                    if q-t>=self.minh and all(abs(q-e)>4 for e in sel):sel.append(q)
                    if len(sel)>=14:break
                for e in sel:
                    self.add(a-1,t-1,z+1,e,'banner')
        return self.banners
    def grid_banners(self,l,t,r,b):
        H,W=self.H,self.W
        # Newspapers often use repeated columns. Infer the column lattice using 
        # vertical gutters and printed rules; not a publisher or fixed position rule.
        ink=self.mark.astype(np.float32).mean(0)
        vertical=self.ver.astype(np.float32).mean(0)
        # Low ink on white gutters OR long vertical strokes; a local minimum is more
        # useful than absolute darkness when the page has full-width ads.
        sm=cv2.blur(ink.reshape(1,-1),(5,1)).ravel()
        smooth=cv2.blur(ink.reshape(1,-1),(max(9,W//40)|1,1)).ravel()
        evidence=smooth-sm+.28*vertical
        opts=[]
        for n in range(4,11):
            step=(r-l)/n;pos=[];qs=[]
            for i in range(1,n):
                pred=l+i*step;d=max(3,int(step*.10));a=max(1,round(pred)-d);z=min(W-1,round(pred)+d+1)
                if z<=a:continue
                q=int(a+np.argmax(evidence[a:z]));pos.append(q);qs.append(float(evidence[q]))
            if len(pos)==n-1:opts.append((np.mean(qs),n,[l]+pos+[r]))
        # Top two plausible grids, favor a supported rather than arbitrary lattice.
        opts=sorted(opts,reverse=True)[:2]
        ii=self.ii[0];hi=self.ii[4];bi=self.ii[-1]
        for support,n,grid in opts:
            if support<.012:continue
            for i,a in enumerate(grid[:-1]):
                for z in grid[i+1:i+3]:
                    if z-a<self.minw:continue
                    # Evaluate inside column rather than the narrow boundary gutters.
                    u=min(z-1,a+2);v=max(u+1,z-2)
                    ro=np.diff(ii[:,v]-ii[:,u])/(v-u);hr=np.diff(hi[:,v]-hi[:,u])/(v-u)
                    bri=np.diff(bi[:,v]-bi[:,u])/(v-u)
                    heads=[]
                    for x,y in runs(bri>.52):
                        if y-x>=3 and y-x<=H*.05 and x>H*.04:heads.append((x,y))
                    if not heads:continue
                    for x,y in heads:self.grid_heads.append((a,x,z,y))
                    gaps=[x for x,y in runs(ro<.055) if y-x>=2]
                    rules=[y for x,y in runs(hr>.77)]
                    for k,(x,y) in enumerate(heads):
                        if x<t or x>b:continue
                        ends=[]
                        for q,e in heads[k+1:k+4]:
                            if q-x>=self.minh:ends.append(q)
                        # Whitespace and actual bottom rules: nearest ones, plus
                        # separators near the next header (or actual page end).
                        ends+= [q for q in gaps+rules if y+3<q and self.minh<=q-x<=H*.38]
                        near=sorted(set(ends))
                        nexthead=next((q for q,e in heads[k+1:] if q-x>=self.minh),None)
                        ranked=near[:6]
                        if nexthead is not None:ranked += sorted(near,key=lambda q:abs(q-nexthead))[:5]+[nexthead]
                        if self.minh<=b-x<=H*.45:ranked.append(b)
                        for q in ranked:
                            if self.minh<=q-x<=H*.53:self.add(a,x-1,z,q,'banner')
    def propose(self,mode='Balanced'):
        H,W=self.H,self.W;mark=self.mark
        self.frames()
        self.banner_proposals()
        # Source-specific native PDF rectangles/image placements, when available.
        for x,y,w,h in self.native.get('regions',[]):
            self.add(x*W,y*H,(x+w)*W,(y+h)*H,'native')
        xd=mark.mean(0);yd=mark.mean(1);xx=np.flatnonzero(xd>.012);yy=np.flatnonzero(yd>.012)
        if len(xx)==0 or len(yy)==0:return self.boxes
        l,r,t,b=int(xx[0]),int(xx[-1]+1),int(yy[0]),int(yy[-1]+1)
        self.add(l,t,r,b,'full');self.add(0,0,W,H,'full')
        self.grid_banners(l,t,r,b)
        # Local whitespace connected components: dilation/closing spans actual paragraph text.
        for kx,ky in ((.005,.002),(.010,.004),(.020,.008),(.030,.014)):
            kern=np.ones((max(2,round(H*ky)),max(2,round(W*kx))),np.uint8)
            m=cv2.morphologyEx(mark,cv2.MORPH_CLOSE,kern)
            m=cv2.dilate(m,np.ones((3,3),np.uint8))
            for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,w,h=cv2.boundingRect(c)
                if w*h>=self.mina*1.5 and cv2.contourArea(c)>.20*w*h:
                    self.add(x,y,x+w,y+h,'component')
        # Disconnect content into panels by true blank strips. Recursive splits preserve
        # sibling regions; unlike global page grids, each region has its own gutters.
        def split(a,c,z,d,depth=0):
            if depth>8 or z-a<self.minw or d-c<self.minh:return
            p=mark[c:d,a:z];xs=np.flatnonzero(p.mean(0)>.015);ys=np.flatnonzero(p.mean(1)>.015)
            if not len(xs) or not len(ys):return
            x1,x2,y1,y2=a+xs[0],a+xs[-1]+1,c+ys[0],c+ys[-1]+1
            self.add(x1,y1,x2,y2,'split')
            opts=[]
            for ax,den,lim,off in [(0,p.mean(0),self.minw,a),(1,p.mean(1),self.minh,c)]:
                for i,j in runs(den<.02):
                    if i<lim or len(den)-j<lim or j-i<2:continue
                    opts.append(((j-i)/max(1,len(den))*(1+min(i,len(den)-j)/len(den)),ax,off+(i+j)//2))
            if opts:
                _,ax,k=max(opts)
                if ax==0:split(a,c,k,d,depth+1);split(k,c,z,d,depth+1)
                else:split(a,c,z,k,depth+1);split(a,k,z,d,depth+1)
        split(l,t,r,b)
        # Derive column spans from actual separators and border endpoints.
        spans=set([(l,r)])
        gutters=[l,r]
        for a,z in runs(xd<.035):
            if z-a>=2 and l+self.minw<a<r-self.minw:gutters.append((a+z)//2)
        hist=np.zeros(W+1,np.float32)
        for a,k,z in self.hs:
            if z-a>W*.055:hist[a]+=z-a;hist[min(W,z)]+=z-a
        for a,k,z in self.vs:hist[k]+=min(z-a,H*.40)
        hist=cv2.GaussianBlur(hist.reshape(1,-1),(9,1),0).ravel()
        for k in np.argsort(hist)[::-1]:
            if hist[k]<W*.10:break
            if l<k<r and all(abs(k-j)>W*.025 for j in gutters):gutters.append(int(k))
            if len(gutters)>=14:break
        gutters=sorted(set(gutters))
        for i,a in enumerate(gutters):
            for z in gutters[i+1:i+5]:
                if z-a>=self.minw:spans.add((a,z))
        for a,k,z in self.hs[:85]:
            if z-a<W*.045:continue
            if all(abs(a-c)+abs(z-d)>W*.010 for c,d in spans):spans.add((a,z))
        # Vertical whitespace + horizontal rules within each column. Pair neighboring
        # boundaries without over-generating page-size rectangles.
        ii=self.ii[0]; hi=self.ii[4];ys_all=np.arange(H+1)
        for a,z in spans:
            if z-a<self.minw:continue
            ro=np.diff(ii[:,z]-ii[:,a])/(z-a);hr=np.diff(hi[:,z]-hi[:,a])/(z-a)
            es=[(t,2.),(b,2.)]
            for i,j in runs(ro<.032):
                if j-i>=2 and t<=i<b:es.append(((i+j)//2,min(1.,(j-i)/6)))
            for i,j in runs(hr>.68):
                if t<=i<b:es.append(((i+j)//2,1.1))
            sel=[]
            for k,q in sorted(es,key=lambda v:-v[1]):
                if all(abs(k-x)>max(6,H*.007) for x in sel):sel.append(k)
                if len(sel)>=24:break
            sel=sorted(sel)
            for i,u in enumerate(sel[:-1]):
                for v in sel[i+1:i+5]:
                    if v-u<self.minh or (v-u)*(z-a)<self.mina:continue
                    if ro[u:v].mean()<.04:continue
                    xs=np.flatnonzero(np.diff(ii[v,a:z+1]-ii[u,a:z+1])/(v-u)>.014);ys=np.flatnonzero(ro[u:v]>.014)
                    if len(xs) and len(ys) and xs[-1]-xs[0]>(z-a)*.65 and ys[-1]-ys[0]>(v-u)*.40:
                        self.add(a+xs[0],u+ys[0],a+xs[-1]+1,u+ys[-1]+1,'space')
                if H*.025<b-u<H*.55:self.add(a,u,z,b,'strip')
                if H*.025<u-t<H*.25:self.add(a,t,z,u,'strip')
        return self.boxes
    def features(self,boxes,cheap=False):
        H,W=self.H,self.W
        a=np.asarray([q.xyxy for q in boxes],dtype=int).reshape(-1,4)
        if not len(a):return np.empty((0,0),np.float32)
        x,y,X,Y=a.T;w=X-x;h=Y-y
        def avg(ii,l,t,r,b):
            l,t,r,b=np.clip(l,0,W),np.clip(t,0,H),np.clip(r,0,W),np.clip(b,0,H)
            return (ii[b,r]-ii[t,r]-ii[b,l]+ii[t,l])/np.maximum(1,(r-l)*(b-t))
        f=[w/W,h/H,w*h/(W*H),x/W,y/H,(W-X)/W,(H-Y)/H,np.log(w/h)]
        f.extend(np.array([b.source==s for b in boxes],float) for s in SOURCES)
        for i,ii in enumerate(self.ii):
            f.append(avg(ii,x,y,X,Y))
            n=3 if i<4 else 2
            if not cheap:
                for dy in range(n):
                    for dx in range(n):f.append(avg(ii,x+w*dx//n,y+h*dy//n,x+w*(dx+1)//n,y+h*(dy+1)//n))
            # Fixed-pixel narrow edge plus proportional contrast outside each side.
            for k in ((.025,) if cheap else (.025,.10)):
                dx=np.maximum(2,(w*k).astype(int));dy=np.maximum(2,(h*k).astype(int))
                f.extend([avg(ii,x,y,X,y+dy),avg(ii,x,Y-dy,X,Y),avg(ii,x,y,x+dx,Y),avg(ii,X-dx,y,X,Y),avg(ii,x,y-dy,X,y),avg(ii,x,Y,X,Y+dy),avg(ii,x-dx,y,x,Y),avg(ii,X,y,X+dx,Y)])
        sides=self.four_sides(a);f.extend(sides.T);f.extend([sides.min(1),sides.mean(1),(sides>.55).sum(1)])
        # Actual page framing context, distinguishing dense ads from editorial layouts.
        for q in self.ii:f.append(np.full(len(a),q[-1,-1]/(H*W)))
        f.extend([np.full(len(a),len(self.hs)/200),np.full(len(a),len(self.vs)/200),np.full(len(a),len(self.frameboxes)/50)])
        if cheap:return np.column_stack(f).astype(np.float32)
        # A proper notice usually begins at a wide solid heading, whereas a partial
        # crop contains headings in its middle or immediately before its lower edge.
        if self.banners:
            bn=np.asarray(self.banners)
            inter=np.maximum(0,np.minimum(X[:,None],bn[:,2])-np.maximum(x[:,None],bn[:,0]))/np.maximum(1,w[:,None])
            dy=bn[None,:,1]-y[:,None]
            top=(np.abs(dy)<=np.maximum(7,h[:,None]*.12))
            bottom=(np.abs(bn[None,:,1]-Y[:,None])<=np.maximum(7,h[:,None]*.08))
            inside=(dy>np.maximum(7,h[:,None]*.15))&(bn[None,:,1]<Y[:,None]-3)
            f.extend([(inter*top).max(1),(inter*bottom).max(1),((inter>.70)&inside).sum(1),np.full(len(a),len(self.banners)/40)])
        else:f.extend([np.zeros(len(a))]*4)
        # Evidence for an actual stack of independent ads, not one huge news column.
        if self.grid_heads:
            gh=np.unique(np.asarray(self.grid_heads)//3,axis=0)*3
            # Chunk to keep the feature builder memory-bounded on busy pages.
            ctx=[]
            for sl in range(0,len(a),512):
                L,T,R,B=a[sl:sl+512].T;ww=R-L;hh=B-T
                inter=np.maximum(0,np.minimum(R[:,None],gh[:,2])-np.maximum(L[:,None],gh[:,0]))
                same=(np.abs(L[:,None]-gh[:,0])<=np.maximum(7,ww[:,None]*.13))&(np.abs(R[:,None]-gh[:,2])<=np.maximum(7,ww[:,None]*.13))
                delta=gh[None,:,1]-T[:,None]
                before=(delta< -5)&same;after=(gh[None,:,1]-B[:,None]>5)&same
                top=same&(np.abs(delta)<=np.maximum(6,hh[:,None]*.07))
                bottom=same&(np.abs(gh[None,:,1]-B[:,None])<=np.maximum(6,hh[:,None]*.07))
                internal=same&(delta>np.maximum(7,hh[:,None]*.12))&(gh[None,:,1]<B[:,None]-7)
                ctx.append(np.column_stack([top.any(1),bottom.any(1),internal.sum(1),before.sum(1),after.sum(1),same.sum(1)]))
            f.extend(np.concatenate(ctx,axis=0).T)
        else:f.extend([np.zeros(len(a))]*6)
        # Local frame-center density is calculated via an integral image, not quadratic overlap.
        fr=cv2.integral(self.frame_center.astype(np.float32),sdepth=cv2.CV_64F)
        f.extend([avg(fr,x,y,X,Y)*W*H,avg(fr,x-w//2,y-h//2,X+w//2,Y+h//2)*W*H])
        # Native text-area and semantic hints (optional evidence, never a hard filter).
        for mp in self.native.get('maps',[]):
            ni=cv2.integral(cv2.resize(mp,(W,H),interpolation=cv2.INTER_NEAREST).astype(np.float32),sdepth=cv2.CV_64F)
            f.extend([avg(ni,x,y,X,Y),avg(ni,x,y,X,y+h//4),avg(ni,x,Y-h//4,X,Y)])
        if not self.native.get('maps'):
            f.extend([np.zeros(len(a))]*9)
        return np.column_stack(f).astype(np.float32)

def gate_columns():
    # Match the cheap descriptor's order to the full descriptor exactly.
    cols=list(range(16));offset=16
    for i in range(10):
        n=3 if i<4 else 2
        cols.append(offset);cols.extend(range(offset+1+n*n,offset+1+n*n+8));offset+=1+n*n+16
    cols.extend(range(offset,offset+20))
    return np.asarray(cols,dtype=int)
