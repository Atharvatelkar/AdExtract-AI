import sys,tempfile
from pathlib import Path
import numpy as np,cv2,fitz
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vm_adextract.engine import render,crop_pdf
from vm_adextract.native_v5 import extract
from vm_adextract.layout_v5 import Page,gate_columns,image
from vm_adextract.regions import Box
def main():
    cv2.setNumThreads(1)
    rgb=np.full((800,500,3),255,np.uint8)
    rgb[100:400,100:350]=[230,50,80]
    rgb[450:700,60:400]=[20,190,60]
    with tempfile.TemporaryDirectory() as t,fitz.open() as doc:
        p=doc.new_page(width=500,height=800)
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));assert ok
        p.insert_image(p.rect,stream=buf.tobytes())
        n=extract(p);assert n['raster_long']==800,n
        native=render(p,800);size=render(p,400).shape
        b=Box(55,60,80,100);fn=Path(t)/'crop.png'
        clip,w,h=crop_pdf(p,b,size,fn,300,3600,native_rgb=native)
        arr=np.asarray(Image.open(fn));assert tuple(arr[arr.shape[0]//2,arr.shape[1]//2])==(230,50,80)
        assert 150<=w<=165 and 195<=h<=205,(w,h)
        p.draw_rect(fitz.Rect(0,0,100,100),color=(0,0,1))
        assert extract(p).get('raster_long') is None
        page=Page(image(native));boxes=page.propose();assert boxes
        a=page.features(boxes[:100]);b=page.features(boxes[:100],cheap=True)
        assert np.array_equal(a[:,gate_columns()],b)
    print('PASS: native scan lossless crop, overlay fallback, cheap/full descriptor parity')
if __name__=='__main__':main()
