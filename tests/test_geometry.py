import tempfile,sys
from pathlib import Path
import numpy as np
import fitz
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vm_adextract.engine import render,crop_pdf
from vm_adextract.detect import Box
from vm_adextract.regions import iou_matrix
from vm_adextract.tree_model import choose
def main():
    with tempfile.TemporaryDirectory() as t:
        for rot in (0,90,180,270):
            with fitz.open() as d:
                p=d.new_page(width=200,height=300)
                for rect,col in [((0,0,100,150),(1,0,0)),((100,0,200,150),(0,1,0)),((0,150,100,300),(0,0,1)),((100,150,200,300),(1,1,0))]:p.draw_rect(fitz.Rect(*rect),fill=col,color=None)
                p.set_rotation(rot);im=render(p,300);h,w=im.shape[:2];b=Box(w//10,h//10,w//4,h//4);out=Path(t)/f'{rot}.png'
                crop_pdf(p,b,im.shape,out,100,1000);pix=np.array(Image.open(out))
                assert np.array_equal(im[h//5,w//5],pix[pix.shape[0]//2,pix.shape[1]//2,:3]),rot
    boxes=np.array([[0,0,.5,.5],[.1,.1,.3,.3],[.5,.5,.2,.2]])
    assert list(choose(boxes,np.array([.8,.9,.7]),.5,.35))==[1,2]
    assert iou_matrix([[0,0,1,1]],[[0,0,1,1]])[0,0]==1.
    print('PASS: rotated PDF crop geometry, crop suppression, IoU')
if __name__=='__main__':main()
