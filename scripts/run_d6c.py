"""Run E30 from the project root. The full panel requires a completed pilot."""
import sys, time, json, argparse, subprocess, platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from filelock import FileLock
from d6c_check import freeze,grid,reconcile,forecast,read
from d6c_inputs import C,D,ROOT,OUT,KEYS,CACHE,HOME,JsonlLog,sha,check,digest,atomic_write_json,tokenizer,render
from pcm.health import GpuTelemetry,interruption_record,preflight,classify_failure,EXIT_GPU_LOST
from pcm.readers.readiness import inventory,layout,server,answer
from pcm.eval import metrics
from d6c_adapter import measure,selector,prepare,completion,psutil,torch


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


class Clock:
    def __init__(self):
        self.p=OUT/'clock.json'
        self.old=read(self.p)['charged_s'] if self.p.exists() else 0
        self.start=time.monotonic()

    def save(self,reserve=0):
        elapsed=self.old+time.monotonic()-self.start
        check(0<=reserve and elapsed+reserve<3600*D['cap_gpu_hours'],'E30 cap')
        atomic_write_json(self.p,dict(charged_s=elapsed+reserve,elapsed_s=elapsed))


def fixture(s,tok,r):
    _,ids=render(tok,r,'Reply with the single number 619. No explanation.')
    cold=answer(s,tok,r,ids,32)
    stream=completion(s,tok,r,ids,32)
    warm=completion(s,tok,r,ids,32,True)
    check(stream['output_hash']==cold['output_hash'] and stream['stop']==cold['stop'],'stream mismatch')
    return dict(cold=cold,stream=stream,warm=warm,reuse=warm['output_hash']==stream['output_hash'] and warm['cache_hit']>0)


def probe_panel(s,tok,r,key,obj):
    from d6c_inputs import prompt
    source='The shade is teal.'+' wind'*64000
    n=len(tok.encode(source,add_special_tokens=False))
    x=dict(id='transport-check',context=source,question='Which shade was named?',instruction='Name the shade.',
           benchmark='synth',task='S1',evidence=[dict(char_start=0,char_end=18)])
    size=len(render(tok,r,prompt(x,'native'))[1])+16
    check(62000<=size<=65536,'probe length')
    row=dict(k=64,reserve=16,readers={key:dict(tokens=n,spans=[[0,4]],formatted_reserve=size)})
    result={}
    for arm in D['controls']:
        ids,meta,idx=prepare(x,row,key,arm,tok,obj)
        cold=completion(s,tok,r,ids,16)
        second,_,_=prepare(x,row,key,arm,tok,obj,idx)
        check(second==ids,'probe prompt drift')
        warm=completion(s,tok,r,second,16,True)
        result[arm]=dict(cold=cold,warm=warm,matched=cold['output_hash']==warm['output_hash'],index_s=meta['index_s'])
        print(arm,len(ids),cold['prefill'],warm['cache_hit'],result[arm]['matched'],flush=True)
    return result


def run(args):
    rows,sig=freeze(args.stage=='freeze')
    plan=grid(rows)
    check(len(plan)==1440 and sum(x['pilot'] for _,x,_ in plan.values())==180,'grid')
    journal=JsonlLog(OUT/'runs.jsonl')
    ok,failed=reconcile(plan,sig,journal)
    print('E30',len(ok),'done',len(failed),'failed',len(plan)-len(ok),'remaining',sig,flush=True)
    if args.stage in ('check','freeze'):return
    check(not git('status','--porcelain','--','pcm','scripts','configs','tests','DEVIATIONS.md'),'dirty source')
    rev=git('rev-parse','HEAD')
    lock=read(OUT/'freeze.json')
    check(lock['signature']==sig and lock['manifest']==sha(OUT/'manifest.json'),'unfrozen run')
    pending={a['attempt']:a['id'] for a in JsonlLog(OUT/'attempts.jsonl').rows()}
    for a in journal.rows():pending.pop(a['attempt'],None)
    failed.update(set(pending.values())-set(ok))
    check(not failed or args.retry_failed,'failed IDs require --retry-failed')
    clock=Clock()
    if args.stage=='full' and len(ok)<len(plan):
        check((OUT/'pilot.json').exists(),'pilot first')
        proj=forecast(plan,ok)
        check(clock.old/3600+proj['forecast_hours']<=D['cap_gpu_hours'],'forecast exceeds cap')
    target={uid for uid,(_,x,_) in plan.items() if args.stage=='full' or x['pilot']}
    if args.stage!='probe' and target<=ok.keys():
        forecast(plan,ok)
        print('E30',args.stage,'complete',len(target))
        return
    preflight(min_free_vram_gib=20,min_free_ram_gib=4,min_free_disk_gib=3,disk_path=OUT)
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
                check(f['reuse'],'Gemma exact repeat failed')
                emb.encode_documents(['The gull crossed the shoreline at noon.'])
                emb.encode_query('When did the gull cross?')
                torch.cuda.synchronize()
                JsonlLog(OUT/'loads.jsonl').append(dict(id=str(time.time_ns()),startup_s=time.monotonic()-clock.start,reader=key,stage=args.stage,git_commit=rev,signature=sig,
                    loading_s=s.ready_s,embed_load_s=embed_load,layout=cfg,fixture=f,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    python=sys.version,platform=platform.platform(),power=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,power.limit,memory.total','--format=csv'],text=True).strip()))
                print(key,'stream valid. Reuse',f['reuse'],flush=True)
                if args.stage=='probe':
                    sample=probe_panel(s,tok,r,key,objects[False])
                    JsonlLog(OUT/'probes.jsonl').append(dict(id=str(time.time_ns()),signature=sig,git_commit=rev,arms=sample))
                    continue
                env=list(JsonlLog(OUT/'loads.jsonl').rows())[-1]
                atomic_write_json(OUT/'env.json',env)
                attempts=JsonlLog(OUT/'attempts.jsonl')
                for i,uid in enumerate(todo):
                    clock.save(600)
                    _,row,arm=plan[uid]
                    meta=dict(id=uid,attempt=str(time.time_ns()),load=env['id'],first=arm==row['order'][0],reader=key,example=row['id'],document=row['document'],task=row['task'],k=row['k'],arm=arm,pilot=row['pilot'],
                              depth=row['depth'],source=row['source'],signature=sig,git_commit=rev,git_dirty=False)
                    attempts.append(dict(meta,status='started'))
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
                        if kind=='gpu_lost':raise
                        raise
                    print(key,i+1,'/',len(todo),uid,round(y['wall'],2),flush=True)
    finally:clock.save()
    if args.stage=='probe':return
    ok,failed=reconcile(plan,sig,journal)
    check(not failed and target<=ok.keys(),'incomplete run')
    forecast(plan,ok)
    print('E30',args.stage,'complete',len(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['check','freeze','probe','pilot','full'],required=True)
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    with FileLock(str(ROOT/'logs/e30.lock'),timeout=0):
        if args.stage in ('check','freeze'):
            run(args)
        else:
            try:
                with GpuTelemetry(ROOT/'logs/E30_native/gpu_telemetry.csv'):
                    run(args)
            except Exception as exc:
                if classify_failure(exc)!='gpu_lost':raise
                atomic_write_json(OUT/f'interrupted_{time.time_ns()}.json',interruption_record(exc))
                raise SystemExit(EXIT_GPU_LOST) from exc
