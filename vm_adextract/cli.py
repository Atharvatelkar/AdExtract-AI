import argparse,json,multiprocessing
from .engine import Settings,run_batch
from .locks import FileLock
from .training_store import lock_path

def main():
    parser=argparse.ArgumentParser(description="VM AdExtract offline newspaper advertisement candidate extraction")
    parser.add_argument("inputs",nargs="+");parser.add_argument("-o","--output",required=True)
    parser.add_argument("--mode",choices=["Fast","Balanced","Deep"],default="Deep")
    parser.add_argument("--device",choices=["Auto","CPU"],default="Auto")
    parser.add_argument("--workers",type=int,default=0);parser.add_argument("--model",default=None);parser.add_argument("--fresh",action="store_true")
    a=parser.parse_args();kwargs={} if a.model is None else {"model":a.model}
    def progress(e):
        if e["type"]=="start": print(f'{e["total"]} pages | {e["backend"]} | {e["workers"]} workers',flush=True)
        elif e["type"]=="progress" and (e["done"]%10==0 or e["done"]==e["total"]): print(f'{e["done"]}/{e["total"]} pages | {e["ads"]} candidates | {e["elapsed"]:.1f}s',flush=True)
    with FileLock(lock_path(), "Close the app or other training/processing window first."):
        result,_=run_batch(a.inputs,a.output,Settings(mode=a.mode,device=a.device,workers=a.workers,resume=not a.fresh,**kwargs),progress)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 1 if result["errors"] or result.get("unprocessed_pages") else 0

if __name__=="__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
