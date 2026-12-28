"""Evaluate a real output CSV against manually annotated pages in an explicit split."""
import csv,json,sys,os
from pathlib import Path
import numpy as np
from fit_v3 import match,metrics
def evaluate(annotations,csv_path,split):
    pages=json.loads(Path(annotations).read_text(encoding='utf-8'));rows=list(csv.DictReader(open(csv_path,encoding='utf-8-sig')))
    pages=[p for p in pages if p['split']==split]
    results={}
    for threshold in (.5,.75):
        total=np.zeros(3,int);detail=[]
        for p in pages:
            boxes=[json.loads(r['box_normalized']) for r in rows if Path(r['pdf']).name==p['pdf'] and int(r['page'])==p['page'] and r.get('review')!='rejected']
            a=match(boxes,p['ads'],p['ignore'],threshold);total+=a
            detail.append({'id':p['id'],'pdf':p['pdf'],'page':p['page'],'candidates':len(boxes),**metrics(a)})
        results[str(threshold)]={**metrics(total),'pages':len(pages),'annotated_ads':sum(len(p['ads']) for p in pages),'detail':detail}
    return results
if __name__=='__main__':
    print(json.dumps(evaluate(*sys.argv[1:4]),indent=2,ensure_ascii=False))
