"""E28. Run from the project root. All timed work shares the same cap."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import random
import subprocess
import time
from filelock import FileLock
from pcm.readers.readiness import C,HOME,ROOT,server,inventory,check,tokenizer,answer,layout,digest,render,sha
from pcm.runlog import JsonlLog, atomic_write_json
from pcm.health import preflight, classify_failure, EXIT_GPU_LOST
from d6a_probe import probe


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main(args):
    HOME.mkdir(exist_ok=True,parents=True)
    check(not git('status','--porcelain','--','pcm','scripts','configs','tests','DEVIATIONS.md'), 'dirty source')
    rev=git('rev-parse','HEAD')
    preflight(min_free_vram_gib=2,min_free_ram_gib=2,min_free_disk_gib=1,disk_path=HOME)
    import platform,torch,transformers
    atomic_write_json(HOME/'env.json',dict(commit=rev,python=sys.version,platform=platform.platform(),
                      torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__,
                      device=torch.cuda.get_device_name(),power=subprocess.check_output(['nvidia-smi',
                      '--query-gpu=driver_version,power.limit,memory.total','--format=csv'],text=True).strip()))
    journal=JsonlLog(HOME/'runs.jsonl')
    if args.stage=='full':
        from d6a_controls import validate_saved
        path=HOME/'manifest.json'
        records=list(journal.rows())
        for key,r in C['readers'].items():
            if args.reader and key!=args.reader:
                continue
            validate_saved(records,read(path)['rows'],key,sha(path),sha(ROOT/'configs/d6a_readiness.yaml'),True)
            probes={x['id'] for x in records if x['status']=='ok' and x['reader']==key}
            check(key+'/fixtures' in probes and all(key+'/capacity/'+str(n) in probes
                  for n in C['capacity'] if n<=r['native']),'missing probe '+key)
    capfile=HOME/'clock.json'
    spent=read(capfile)['charged_s'] if capfile.exists() else 0
    start=time.monotonic()
    def checkpoint(reserve=0):
        used=spent+time.monotonic()-start
        check(used+reserve<=3600*C['cap_gpu_hours'],'E28 cap')
        atomic_write_json(capfile,dict(charged_s=used+reserve,elapsed_s=used,commit=rev))
    def save(row):
        journal.append(dict(row,git_commit=rev,git_dirty=False,config=sha(ROOT/'configs/d6a_readiness.yaml')))
        print(row['id'],row['status'],round(row.get('seconds',0),2),flush=True)
        checkpoint(300)
    try:
        for key,r in C['readers'].items():
            if args.reader and args.reader!=key:
                continue
            prior={x['id']:x for x in journal.rows() if x['status']=='ok'}
            if args.stage=='probe' and key+'/capacity/'+str(r['native']) in prior:
                continue
            p=HOME/(key+'.json')
            old=read(p) if p.exists() else None
            x=inventory(r,old)
            if old:
                check(x==old,'changed identity')
            else:
                atomic_write_json(p,x)
            tok=tokenizer(r)
            checkpoint(600)
            print('loading',key,flush=True)
            try:
                with server(r) as s:
                    if key+'/capacity/'+str(r['native']) not in prior:
                        check(args.stage!='full','probe required')
                        probe(key,r,s,tok,save,prior)
                    if args.stage!='probe':
                        layout(s,r)
                        from d6a_controls import evaluate
                        evaluate(key,r,s,tok,save,prior,args.stage)
            except Exception as e:
                kind=classify_failure(e)
                if kind=='gpu_lost':
                    atomic_write_json(HOME/f'interrupted_{time.time_ns()}.json',dict(reader=key,error=str(e),commit=rev))
                    raise SystemExit(EXIT_GPU_LOST)
                save(dict(id=key+'/'+args.stage+'/incident',reader=key,status='unsupported' if isinstance(e,ValueError) else 'error',error=str(e)[:1600]))
                print(repr(e)[:720],flush=True)
                if args.stage=='full':
                    raise
    finally:
        checkpoint()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['probe','pilot','full'],required=True)
    ap.add_argument('--reader',choices=list(C['readers']))
    with FileLock(str(ROOT/'logs/e28.lock'),timeout=0):
        main(ap.parse_args())
