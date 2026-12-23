"""Run E29 from the project root. The full panel requires a completed pilot."""
import sys, time, json, argparse, subprocess, platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from filelock import FileLock
from d6b_check import freeze,grid,reconcile,forecast,read
from d6b_inputs import C,D,ROOT,OUT,KEYS,CACHE,HOME,JsonlLog,sha,check,digest,atomic_write_json,tokenizer,render
from pcm.health import preflight,classify_failure,EXIT_GPU_LOST
from pcm.readers.readiness import inventory,layout,server,answer
from pcm.eval import metrics
from d6b_adapter import ShortWarmStream,selector,prepare,completion,psutil,torch


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


class Clock:
    def __init__(self):
        self.p=OUT/'clock.json'
        self.old=read(self.p)['charged_s'] if self.p.exists() else 0
        self.start=time.monotonic()

    def save(self,reserve=0):
        elapsed=self.old+time.monotonic()-self.start
        check(elapsed+reserve<=3600*D['cap_gpu_hours'],'E29 cap')
        atomic_write_json(self.p,dict(charged_s=elapsed+reserve,elapsed_s=elapsed))


def fixture(s,tok,r):
    _,ids=render(tok,r,'Reply with the single number 619. No explanation.')
    cold=answer(s,tok,r,ids,32)
    stream=completion(s,tok,r,ids,32)
    warm=completion(s,tok,r,ids,32,True)
    check(stream['output_hash']==cold['output_hash'] and stream['stop']==cold['stop'],'stream mismatch')
    return dict(cold=cold,stream=stream,warm=warm,reuse=warm['output_hash']==stream['output_hash'] and warm['cache_hit']>0)


def transport_probe(s,tok,r,key,obj):
    # Held apart from all evaluation tasks and questions.
    source='The shade is teal.\n'+' wind'*34000
    n=len(tok.encode(source,add_special_tokens=False))
    x=dict(id='transport-check',context=source,question='Which shade was named?',instruction='Name the shade.',
           benchmark='synth',task='S1',evidence=[dict(char_start=0,char_end=18)])
    row=dict(k=64,reserve=1,readers={key:dict(tokens=n,spans=[[0,4]])})
    results={}
    for arm in ['pt','m0']:
        ids,stats,_=prepare(x,row,key,arm,tok,obj)
        if arm=='m0':check(len(ids)==32767,'tail capacity')
        res=completion(s,tok,r,ids,1)
        results[arm]=dict(res,index_s=stats['index_s'],selection_s=stats['selection_s'])
    return results


def measure(s,tok,r,x,row,key,arm,obj,reuse):
    start=time.perf_counter()
    s.vram.reset()
    ids,meta,idx=prepare(x,row,key,arm,tok,obj)
    y=completion(s,tok,r,ids,row['reserve'])
    elapsed=time.perf_counter()-start
    peak=s.vram.report()['peak_device_used_gib']
    host=psutil.virtual_memory().used
    warm=dict(valid=False)
    ws=time.perf_counter()
    if reuse:
        second,_,_=prepare(x,row,key,arm,tok,obj,idx)
        check(second==ids,'warm selector drift')
        try:
            warm=completion(s,tok,r,second,row['reserve'],True)
        except ShortWarmStream as exc:
            warm=exc.args[0]
            print('Invalid warm repeat',row['id'],warm,flush=True)
        else:
            warm['valid']=warm['output_hash']==y['output_hash'] and warm['cache_hit']>0
        warm['wall']=time.perf_counter()-ws
    y.update(meta,wall=time.perf_counter()-start,cold_s=elapsed,peak=peak,host=host,warm=warm,warm_s=time.perf_counter()-ws,
             score=metrics.score(y['prediction'],x),prompt_hash=digest(str(ids)))
    return y


def run(args):
    rows,sig=freeze()
    plan=grid(rows)
    check(len(plan)==11200 and sum(x['pilot'] for _,x,_ in plan.values())==1400,'grid')
    journal=JsonlLog(OUT/'runs.jsonl')
    ok,failed=reconcile(plan,sig,journal)
    print('E29',len(ok),'done',len(failed),'failed',len(plan)-len(ok),'remaining',sig,flush=True)
    if args.stage=='check':return
    check(not git('status','--porcelain','--','pcm','scripts','configs','tests','DEVIATIONS.md'),'dirty source')
    rev=git('rev-parse','HEAD')
    lock=read(OUT/'freeze.json')
    check(lock['signature']==sig and lock['manifest']==sha(OUT/'manifest.json'),'unfrozen run')
    check(not failed or args.retry_failed,'failed IDs require --retry-failed')
    clock=Clock()
    if args.stage=='full':
        check((OUT/'pilot.json').exists(),'pilot first')
        proj=forecast(plan,ok)
        check(clock.old/3600+proj['forecast_hours']<=D['cap_gpu_hours'],'forecast exceeds cap')
    target={uid for uid,(_,x,_) in plan.items() if args.stage=='full' or x['pilot']}
    if args.stage!='probe' and target<=ok.keys():
        forecast(plan,ok)
        print('E29',args.stage,'complete',len(target))
        return
    preflight(min_free_vram_gib=16,min_free_ram_gib=4,min_free_disk_gib=3,disk_path=OUT)
    from pcm.index.embed import Embedder
    clock.save(600)
    try:
        t=time.perf_counter()
        emb=Embedder('embedder',batch_size=128)
        embed_load=time.perf_counter()-t
        check(emb.revision==lock['embedder'],'embedder revision')
        for key in KEYS:
            todo=[uid for uid in plan if uid in target and uid not in ok and plan[uid][0]==key]
            if not todo and args.stage!='probe':continue
            clock.save(600)
            r=C['readers'][key]
            identity=read(HOME/(key+'.json'))
            check(inventory(r)==identity,'reader drift')
            tok=tokenizer(r)
            # Only the source tokenizer reads the long document. Every model request is bounded separately.
            tok.model_max_length=10**12
            objects={code:selector(tok,key,code,emb) for code in (True,False)}
            print('loading',key,len(todo),flush=True)
            with server(r) as s:
                cfg=layout(s,r)
                f=fixture(s,tok,r)
                if args.stage=='probe':f['transport']=transport_probe(s,tok,r,key,objects[False])
                emb.encode_documents(['The gull crossed the shoreline at noon.'])
                emb.encode_query('When did the gull cross?')
                torch.cuda.synchronize()
                JsonlLog(OUT/'loads.jsonl').append(dict(id=str(time.time_ns()),reader=key,stage=args.stage,git_commit=rev,signature=sig,
                    loading_s=s.ready_s,embed_load_s=embed_load,layout=cfg,fixture=f,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    python=sys.version,platform=platform.platform(),power=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,power.limit,memory.total','--format=csv'],text=True).strip()))
                print(key,'stream valid. Reuse',f['reuse'],flush=True)
                if args.stage=='probe':continue
                for i,uid in enumerate(todo):
                    clock.save(300)
                    _,row,arm=plan[uid]
                    meta=dict(id=uid,reader=key,example=row['id'],document=row['document'],task=row['task'],k=row['k'],arm=arm,pilot=row['pilot'],
                              depth=row['depth'],source=row['source'],signature=sig,git_commit=rev,git_dirty=False)
                    try:
                        p=CACHE/(digest(row['id'])+'.json')
                        check(sha(p)==row['file'],'source drift')
                        x=read(p)
                        check(x['id']==row['id'] and digest(x['context'])==row['source'],'identity')
                        y=measure(s,tok,r,x,row,key,arm,objects[row['task'].startswith('code:')],f['reuse'])
                        journal.append(dict(meta,status='ok',**y))
                    except Exception as exc:
                        kind=classify_failure(exc)
                        journal.append(dict(meta,status='failed',kind=kind,error=repr(exc)[:800]))
                        if kind=='gpu_lost':raise SystemExit(EXIT_GPU_LOST)
                        raise
                    print(key,i+1,'/',len(todo),uid,round(y['wall'],2),flush=True)
    finally:clock.save()
    if args.stage=='probe':return
    ok,failed=reconcile(plan,sig,journal)
    check(not failed and target<=ok.keys(),'incomplete run')
    forecast(plan,ok)
    print('E29',args.stage,'complete',len(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['check','probe','pilot','full'],required=True)
    parser.add_argument('--retry-failed',action='store_true')
    with FileLock(str(ROOT/'logs/e29.lock'),timeout=0):run(parser.parse_args())
