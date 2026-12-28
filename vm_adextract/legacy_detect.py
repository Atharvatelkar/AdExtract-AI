"""Fast visual candidate detector and optional learned ONNX classifier.
No mandatory OCR. Boxes are in the rendered page coordinate system.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import os
import cv2
import numpy as np

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    score: float = 0.
    source: str = "layout"
    @property
    def xyxy(self): return (self.x,self.y,self.x+self.w,self.y+self.h)
    @property
    def area(self): return self.w*self.h

def overlap(a,b):
    x1,y1,x2,y2=a.xyxy; X1,Y1,X2,Y2=b.xyxy
    inter=max(0,min(x2,X2)-max(x1,X1))*max(0,min(y2,Y2)-max(y1,Y1))
    return inter/max(1,a.area+b.area-inter),inter/max(1,min(a.area,b.area))

def suppress(boxes):
    out=[]
    for b in sorted(boxes,key=lambda b:(b.score,b.area),reverse=True):
        if any(overlap(b,a)[0]>.55 or (overlap(b,a)[1]>.92 and min(b.area,a.area)/max(b.area,a.area)>.66) for a in out): continue
        out.append(b)
    return sorted(out,key=lambda b:(b.y,b.x))

def proposals(rgb, mode="Balanced"):
    height,width=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    # Dark marks and long horizontal/vertical strokes.
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    hk=max(15,int(width*.022)); vk=max(15,int(height*.018))
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(hk,1)))
    vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,vk)))
    lines=cv2.bitwise_or(horizontal,vertical)
    lines=cv2.dilate(lines,np.ones((3,3),np.uint8))
    boxes=[]
    min_w=max(23,int(width*.035)); min_h=max(18,int(height*.017))
    def add(x,y,w,h,src):
        x=max(0,int(x));y=max(0,int(y));w=min(width-x,int(w));h=min(height-y,int(h))
        if w<min_w or h<min_h or w*h<width*height*.0015: return
        if (w>width*.985 and h>height*.985) or w/h>15 or h/w>15: return
        boxes.append(Box(x,y,w,h,source=src))
    cnts,_=cv2.findContours(lines,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x,y,w,h=cv2.boundingRect(c)
        if w<min_w or h<min_h: continue
        # Four side coverage, avoiding stray lines and L-shaped news dividers.
        k=max(3,round(min(w,h)*.045))
        roi=lines[y:y+h,x:x+w]
        top=(roi[:k,:]>0).any(axis=0).mean()
        bot=(roi[-k:,:]>0).any(axis=0).mean()
        lef=(roi[:,:k]>0).any(axis=1).mean()
        rig=(roi[:,-k:]>0).any(axis=1).mean()
        if sum(v>.57 for v in (top,bot,lef,rig))>=3 and min(top,bot,lef,rig)>.27: add(x,y,w,h,"frame")
    # Connected dense marks, useful for blocks with colored backgrounds/photos.
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    chroma=((hsv[:,:,1]>42)&(hsv[:,:,2]>45)).astype(np.uint8)*255
    chroma=cv2.morphologyEx(chroma,cv2.MORPH_CLOSE,np.ones((max(3,int(height*.006)),max(3,int(width*.008))),np.uint8))
    chroma=cv2.morphologyEx(chroma,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    for c in cv2.findContours(chroma,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if cv2.contourArea(c)>w*h*.30 and w*h>width*height*.003: add(x,y,w,h,"color")
    # Whitespace-separated rectangular content groups. Wide and narrow formats.
    mark=(gray<220).astype(np.uint8)*255
    join=cv2.dilate(mark,cv2.getStructuringElement(cv2.MORPH_RECT,(max(3,int(width*.007)),max(3,int(height*.004)))))
    for c in cv2.findContours(join,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if w*h>width*height*.003 and w*h<width*height*.94: add(x,y,w,h,"block")
    # Strong separator between an editorial section and bottom/top strip.
    density=(gray<215).mean(axis=1)
    blank=np.flatnonzero(density<.012)
    bands=np.split(blank,np.where(np.diff(blank)>1)[0]+1) if len(blank) else []
    for band in bands:
        if len(band)<max(3,int(height*.003)): continue
        y=int(band.mean())
        if height*.65<y<height*.94: add(int(width*.02),y,int(width*.96),height-y-int(height*.012),"strip")
        if height*.07<y<height*.32: add(int(width*.02),int(height*.01),int(width*.96),y-int(height*.01),"strip")
    # Search rectangle boundaries even when multiple frames touch. Pair long horizontal
    # strokes with matching spans, then require vertical support on both sides.
    horizontal_segments=[]
    for c in cv2.findContours(horizontal,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if w>=min_w*1.25 and h<max(12,height*.015):
            horizontal_segments.append((x,y+h//2,x+w))
    horizontal_segments=sorted(horizontal_segments,key=lambda x:x[2]-x[0],reverse=True)[:120]
    vertical_d=cv2.dilate(vertical,np.ones((3,max(5,width//100)),np.uint8))
    for i,(l,t,r) in enumerate(horizontal_segments):
        for L,B,R in horizontal_segments[i+1:]:
            if abs(l-L)>max(7,(r-l)*.06) or abs(r-R)>max(7,(r-l)*.06):continue
            y1,y2=sorted((t,B));x1=min(l,L);x2=max(r,R)
            if y2-y1<min_h:continue
            left=vertical_d[y1:y2,max(0,x1-5):min(width,x1+6)]
            right=vertical_d[y1:y2,max(0,x2-5):min(width,x2+6)]
            if left.size and right.size and min((left>0).any(axis=1).mean(),(right>0).any(axis=1).mean())>.40:
                add(x1-1,y1-1,x2-x1+3,y2-y1+3,"frame")
    # Trim large bands to their occupied content, preserving white-background notices.
    occupied=(gray<230).astype(np.uint8)
    def trim_band(y1,y2):
        if y2-y1<min_h:return
        roi=occupied[y1:y2,:]
        xs=np.flatnonzero(roi.mean(axis=0)>.015)
        ys=np.flatnonzero(roi.mean(axis=1)>.015)
        if len(xs) and len(ys):add(xs[0],y1+ys[0],xs[-1]-xs[0]+1,ys[-1]-ys[0]+1,"strip")
    for band in bands:
        if len(band)<max(2,int(height*.0015)):continue
        y=int(band.mean())
        if height*.45<y<height*.93:trim_band(y,height)
        if height*.07<y<height*.4:trim_band(0,y)
        if height*.04<y<height*.22:trim_band(y,height)
    # Full-page possibility: low or high score according to layout model.
    boxes.append(Box(0,0,width,height,source="full"))
    # Remove nearly identical proposal duplicates, frame is preferred.
    order={"frame":4,"strip":3,"color":2,"block":1,"full":0}
    out=[]
    for b in sorted(boxes,key=lambda q:(order[q.source],q.area),reverse=True):
        if not any(overlap(b,a)[0]>.80 for a in out): out.append(b)
    return out

FEATURE_COUNT=38
def features(rgb,b):
    H,W=rgb.shape[:2]; x,y,w,h=b.x,b.y,b.w,b.h
    p=rgb[y:y+h,x:x+w]
    if not p.size: return np.zeros(FEATURE_COUNT,np.float32)
    p=cv2.resize(p,(96,96),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(p,cv2.COLOR_RGB2GRAY); hsv=cv2.cvtColor(p,cv2.COLOR_RGB2HSV)
    dark=gray<170; color=hsv[:,:,1]>45
    row=dark.mean(axis=1); col=dark.mean(axis=0)
    edge=cv2.Canny(gray,60,140)>0
    top=dark[:4,:].mean(); bottom=dark[-4:,:].mean(); left=dark[:,:4].mean(); right=dark[:,-4:].mean()
    values=[w/W,h/H,w*h/(W*H),x/W,y/H,math.log(max(.01,w/h)),dark.mean(),color.mean(),(gray>235).mean(),gray.std()/128,
      hsv[:,:,1].mean()/255,hsv[:,:,1].std()/128,edge.mean(),row.std(),col.std(),(row<.05).mean(),(col<.05).mean(),
      top,bottom,left,right, max(top,bottom,left,right),min(top,bottom,left,right),
      *[float(dark[a:a+48,c:c+48].mean()) for a in (0,48) for c in (0,48)],
      *[float(color[a:a+48,c:c+48].mean()) for a in (0,48) for c in (0,48)],
      *[float(b.source==s) for s in ("frame","color","block","strip","full")],
      (row>.35).mean(),(col>.35).mean()]
    assert len(values)==FEATURE_COUNT
    return np.asarray(values,dtype=np.float32)

def heuristic(f):
    scale,amp,area,x,y,aspect,ink,col,white,_,*rest=f
    isframe=f[31]; iscolor=f[32]; isblock=f[33]; isstrip=f[34]; isfull=f[35]
    # Scores are priorities, not calibrated probabilities.
    score=.20+.35*isframe+.17*iscolor+.12*isstrip+.08*min(1,col*3)+.10*min(1,area*8)
    if ink<.025: score-=.25
    if white>.95: score-=.15
    if isfull: score=.30+min(.27,col*.7)
    if isblock: score+=min(.14,col*.55)
    return float(np.clip(score,0,1))

class Detector:
    def __init__(self,model=None,device="Auto",threads=2):
        self.session=None
        self.weights=None
        self.backend="CPU / visual layout"
        self.note="Untrained layout mode: candidates need review."
        if model and Path(model).is_file():
            try:
                with np.load(model,allow_pickle=False) as data:
                    self.weights={k:data[k] for k in data.files}
                self.backend="CPU / local learned region classifier"
                self.note="Experimental learned classifier; review output."
            except Exception as e:
                self.note=f"Model unavailable; layout fallback: {e}"
        # Optional offline hardware path, used only when the local OpenCV build
        # and drivers actually provide a supported accelerator.
        gpu_model=Path(model).with_name("ad_regions_gpu.onnx") if model else None
        if self.weights is not None and device!="CPU" and gpu_model and gpu_model.is_file():
            backends=[]
            try:
                if cv2.cuda.getCudaEnabledDeviceCount()>0:
                    backends.append((cv2.dnn.DNN_BACKEND_CUDA,cv2.dnn.DNN_TARGET_CUDA,"CUDA"))
            except Exception: pass
            try:
                if cv2.ocl.haveOpenCL():
                    cv2.ocl.setUseOpenCL(True)
                    if cv2.ocl.useOpenCL(): backends.append((cv2.dnn.DNN_BACKEND_OPENCV,cv2.dnn.DNN_TARGET_OPENCL,"OpenCL"))
            except Exception: pass
            for be,target,label in backends:
                try:
                    if target not in cv2.dnn.getAvailableTargets(be):continue
                    net=cv2.dnn.readNetFromONNX(str(gpu_model));net.setPreferableBackend(be);net.setPreferableTarget(target)
                    fs=np.random.default_rng(42).normal(size=(64,FEATURE_COUNT)).astype(np.float32)
                    expected=self._numpy_predict(fs)
                    net.setInput(self._standardize(fs)); result=net.forward().reshape(-1)
                    if not np.allclose(result,expected,atol=.01,rtol=.02):continue
                    # Use GPU if supported and beneficial. For tiny models a CPU often wins.
                    import time
                    t=time.perf_counter()
                    for _ in range(12): self._numpy_predict(fs)
                    cpu_time=time.perf_counter()-t
                    t=time.perf_counter()
                    for _ in range(12):net.setInput(self._standardize(fs));net.forward()
                    gpu_time=time.perf_counter()-t
                    if gpu_time>=cpu_time:continue
                    self.session=net;self.backend=f"{label} / accelerated learned region classifier";break
                except Exception: continue
    def _standardize(self,fs):
        d=self.weights
        return np.ascontiguousarray((fs-d["offset"])*d["scale"],dtype=np.float32)
    def _numpy_predict(self,fs):
        d=self.weights
        a=self._standardize(fs)
        for n in range(3):
            a=a@d[f"w{n}"]+d[f"b{n}"]
            if n<2:a=np.maximum(a,0)
        return (1/(1+np.exp(-np.clip(a,-40,40)))).reshape(-1)
    def predict(self,rgb,mode="Balanced"):
        candidates=proposals(rgb,mode)
        fs=np.stack([features(rgb,b) for b in candidates])
        scores=np.array([heuristic(f) for f in fs])
        if self.weights is not None:
            try:
                if self.session is not None:
                    self.session.setInput(self._standardize(fs));probs=self.session.forward().reshape(-1)
                else: probs=self._numpy_predict(fs)
                scores=.77*probs+.23*scores
            except Exception as e:
                self.session=None;self.backend="CPU / local learned region classifier"
                self.note=f"Accelerator failed; local CPU fallback: {e}"
                scores=.77*self._numpy_predict(fs)+.23*scores
        threshold={"Fast":.48,"Balanced":.39,"Deep":.28}.get(mode,.39)
        for b,s in zip(candidates,scores): b.score=float(s)
        kept=[b for b in candidates if b.score>=threshold]
        # Drop probable inner image fragments when a framed region encloses them.
        frames=[b for b in kept if b.source=="frame"]
        kept=[b for b in kept if b.source=="frame" or not any(f.area>b.area*1.15 and overlap(b,f)[1]>.9 for f in frames)]
        # Avoid emitting an entire mixed editorial page as a second crop when a
        # distinct large advertisement region was found.
        kept=[b for b in kept if b.source!="full" or not any(a.source!="full" and a.area>b.area*.18 for a in kept)]
        return suppress(kept)
