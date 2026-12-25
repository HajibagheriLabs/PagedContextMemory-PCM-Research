# E26 seed replication. D4 selectors and D5 dense execution are unchanged.
import argparse, hashlib, json, os, statistics, sys, time
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import yaml
from filelock import FileLock
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import d4_summary as d4
import run_d5 as d5
import make_code_data as code
from pcm.eval import runner as R
from pcm.tasks import synth
from pcm.tasks.common import get_tokenizer, load_task_config
from pcm.runlog import JsonlLog, atomic_write_json
from pcm.health import preflight
from run_a4 import Session

F = ROOT/'configs/d9_seeds.yaml'
C = yaml.safe_load(F.read_bytes())
OUT = ROOT/'results'/C['exp']
CACHE = ROOT/'data/cache/E26_seeds'
D = C['dense']
TC = load_task_config()
A = d4.load_config()
B = d5.config()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def grid():
    for method in C['methods'] + ['m1']:
        for seed in C['seeds']:
            for length,n in C['counts'].items():
                for task in C['tasks']:
                    if method=='m1' and (length!=D['length'] or task not in B['core']+B['diagnostics']):
                        continue
                    yield method,seed,length,task,D['count'] if method=='m1' else n


def needed(length,task,full):
    if full:
        return C['counts'][length]
    return D['count'] if length==D['length'] and task in B['core']+B['diagnostics'] else C['pilot']


def source_path(task,length,seed,i):
    return CACHE/(task.split(':')[1]+f'-{length}-{seed}-{i}.json')


def build(full):
    CACHE.mkdir(parents=True,exist_ok=True)
    tok = get_tokenizer(TC['tokenizer'])
    pool = synth.BookPool(synth.ensure_book_cache(tok,TC))
    cc = code.load_config()
    pinned = code.pinned(cc)
    for seed in C['seeds']:
        cc['documents']['test_seed'] = seed
        for length in C['counts']:
            count = needed(length,'code:CR1',full)
            cc['documents']['n_test'][length] = count
            for name,jobs in code.jobs_for(cc,'test',[length]).items():
                info = code._build_repo((name,pinned[name],jobs,cc,ROOT/'logs/e26-code.log'))
                require(not info['failed'],str(info['failed'][:1]))
            for task in C['tasks']:
                if not task.startswith('synth:'):
                    continue
                for i in range(needed(length,task,full)):
                    path = source_path(task,length,seed,i)
                    if not path.exists():
                        item = synth.generate_example(task.split(':')[1],int(length[:-1])*1024,seed,i,tok,pool,length_name=length,cfg=TC)
                        atomic_write_json(path,item)
                print('built',task,length,seed,flush=True)


def examples(task,length,seed,n):
    if task.startswith('code:'):
        return R.load_examples(task,length,n,seed,TC)
    return [dict(d5.read(source_path(task,length,seed,i)),benchmark='synth') for i in range(n)]


def limits():
    from transformers import AutoTokenizer
    probe = R.make_method(d5.method(B,B['orig_ctx'],D['kv'],False))
    tok = AutoTokenizer.from_pretrained(probe.tokenizer_dir(),local_files_only=True)
    tok.model_max_length = 10**12
    probe.prep_tokenizer = tok
    data = {}
    maxima = defaultdict(int)
    for kind,seed,length,task,n in grid():
        if kind!='m1':
            continue
        group = 'code' if task.startswith('code:') else task
        items = []
        for x in examples(task,length,seed,n):
            pre,body,post = probe._segments(x,R.prompt_for(x,TC))
            count = len(pre)+len(body)+len(post)
            room = probe.max_new(x)
            maxima[group] = max(maxima[group],count+room)
            items.append(dict(id=x['id'],doc=x.get('doc_id'),tokens=count,budget=room,prefix=len(pre)+len(body)))
        data[seed,task] = items
    return data,maxima


def method(kind,task,maxima):
    if kind=='m1':
        code_task = task.startswith('code:')
        return d5.method(B,maxima['code' if code_task else task],D['kv'],code_task)
    opts = {}
    if kind=='pt':
        opts.update(page=C['page'],budget=C['budget'])
    if kind=='pa':
        opts.update(page=C['page'],max_budget=C['budget'],theta=C['theta'])
    return d4.method_config(A,kind,task,ctx='long',**opts)


def make_plan(full=False):
    dense,maxima = limits()
    data = {}
    cells = []
    for kind,seed,length,task,n in grid():
        key = (seed,length,task)
        if key not in data:
            count = needed(length,task,full)
            items = examples(task,length,seed,count)
            require(len({x['id'] for x in items})==count,'source coverage')
            data[key] = [dict(id=x['id'],digest=digest(x)) for x in items]
        m = method(kind,task,maxima)
        rows = data[key][:n]
        if kind=='m1':
            rows = [dict(a,**b) for a,b in zip(rows,dense[seed,task],strict=True)]
            require(all(x['tokens']+x['budget']<=m['window'] for x in rows),'dense room')
        cells.append(dict(kind=kind,seed=seed,length=length,task=task,n=n,m=m,hash=R.method_hash(m),rows=rows))
    return dict(config=digest(C),maxima=dict(maxima),cells=cells)


def ids(c,pilot):
    return [d5.row_id(c,r) for r in c['rows'][:C['pilot'] if pilot else c['n']]]


def batches(cells):
    normal = [[c] for c in cells if c['kind']!='m1']
    for seed in C['seeds']:
        normal.extend(d5.groups([c for c in cells if c['seed']==seed and c['kind']=='m1']))
    return normal


def plan_for(full,save):
    path = OUT/('full_plan.json' if full else 'plan.json')
    plan = make_plan(full) if save else d5.read(path)
    require(plan['config']==digest(C),'config drift')
    if full:
        old = d5.read(OUT/'plan.json')
        for c,b in zip(plan['cells'],old['cells'],strict=True):
            require(dict(c,rows=c['rows'][:len(b['rows'])])==b,'pilot drift')
    keys = []
    for c,spec in zip(plan['cells'],grid(),strict=True):
        require(tuple(c[k] for k in ('kind','seed','length','task','n'))==spec,'cell drift')
        m = method(c['kind'],c['task'],plan['maxima'])
        require(m==c['m'] and R.method_hash(m)==c['hash'],'method drift')
        keys.extend(ids(c,not full))
    require(len(keys)==len(set(keys))==(19500 if full else 530),'grid size')
    print('plan',len(keys),plan['maxima'],len(batches(plan['cells'])),digest(plan),flush=True)
    if path.exists():
        require(d5.read(path)==plan,'plan drift')
    elif save:
        atomic_write_json(path,plan)
    return plan['cells']


def audit(cells,pilot,log):
    expected = {key:c for c in cells for key in ids(c,pilot)}
    last = {}
    for r in log.rows():
        uid = r['id']
        require(uid in expected and last.get(uid,{}).get('status')!='ok','unexpected or duplicate '+uid)
        c = expected[uid]
        require(not r['git_dirty'] and r['method_hash']==c['hash'] and all(r[k]==c[k] for k in ('seed','task','length')),'provenance '+uid)
        require(r['status'] in ('ok','failed'),'unexpected status '+uid)
        if r['status']=='ok':
            require(0<=r['score']<=1 and r['prompt_tokens']<=c['m']['window'],'invalid result '+uid)
            if c['kind']=='m1':
                expected_n = next(x['tokens'] for x in c['rows'] if x['id']==r['example_id'])
                require(r['prompt_tokens']==expected_n,'dense truncation '+uid)
        last[uid] = r
    require(not log.bad_lines,'journal damaged')
    return last


def project(cells,last):
    stats = []
    for c in cells:
        sample = [last[u] for u in ids(c,True)]
        require(all(r['status']=='ok' and r['pilot'] for r in sample),'pilot incomplete')
        sec = statistics.mean(d5.seconds(r) for r in sample)
        left = c['n']-sum(last.get(u,{}).get('status')=='ok' for u in ids(c,False))
        stats.append(dict(method=c['kind'],task=c['task'],seed=c['seed'],length=c['length'],seconds=sec,left=left))
    hours = sum(x['seconds']*x['left'] for x in stats)/3600
    print('remaining row hours',hours,'before load and other overhead')
    return dict(hours=hours,cells=stats)


def validate_speed(batch,last):
    c = batch[0]
    if c['kind']=='m1':
        ref = d5.read(ROOT/B['throughput']['reference'])['readers'][c['m']['reader']]['cells']
        return d5.check_batch([dict(b,kv=D['kv']) for b in batch],last,B,ref)
    from run_d4 import throughput_check
    class Sample:
        def cell(self,unused):
            return [last[k] for k in ids(c,True)]
    speed = throughput_check(dict(mcfg=c['m']),A,Sample())
    require(not speed or not speed['slow'],'throughput stop '+c['task'])
    return speed


def run(cells,pilot,retry):
    log = JsonlLog(OUT/'runs.jsonl')
    last = audit(cells,pilot,log)
    require(retry or all(x['status']=='ok' for x in last.values()),'inspect failed IDs before retry')
    if not pilot:
        require((OUT/'pilot.json').exists(),'pilot first')
        project(cells,last)
    session = Session()
    usage = JsonlLog(OUT/'usage.jsonl')
    speeds = []
    try:
        for batch in batches(cells):
            c = batch[0]
            m = c['m']
            todo = {k for b in batch for k in ids(b,pilot) if last.get(k,{}).get('status')!='ok'}
            if todo:
                start = time.perf_counter()
                if session.reader_key!=R.make_method(m).reader_key():
                    session.current = None
                    R.release_readers()
                    session.reader_key = None
                    preflight(18,4,3,OUT)
                data = {}
                n = C['pilot'] if pilot else c['n']
                for b in batch:
                    items = examples(b['task'],b['length'],b['seed'],n)
                    require(all(digest(x)==z['digest'] for x,z in zip(items,b['rows'][:n],strict=True)),'source drift')
                    data[b['task']] = items
                inst = session.method_for(m)
                try:
                    for i in (range(n) if len(batch)>1 else [None]):
                        for b in batch:
                            values = data[b['task']]
                            if i is not None:
                                values = values[i:i+1]
                            pending = [x for x in values if d5.row_id(b,x) in todo]
                            if pending:
                                R.run(m,b['task'],b['length'],None,seed=b['seed'],exp=C['exp'],pilot=pilot,
                                      pilot_n=C['pilot'],retry_failed=retry,method=inst,cfg=TC,examples=pending)
                    last = audit(cells,pilot,log)
                    require(all(last[u]['status']=='ok' for u in todo),'incomplete batch')
                finally:
                    usage.append(dict(id=str(time.time_ns()),method=m['name'],seed=c['seed'],length=c['length'],
                                      tasks=[b['task'] for b in batch],pilot=pilot,seconds=time.perf_counter()-start,
                                      peak=inst.engine.vram().get('peak_device_used_gib')))
                    session.current = inst = None
            speeds.append(validate_speed(batch,last))
    finally:
        session.current = None
        R.release_readers()
    result = project(cells,last)
    usage_rows = list(usage.rows())
    result.update(speeds=speeds,peak=max((x['peak'] or 0 for x in usage_rows),default=0),
                  measured_hours=sum(x['seconds'] for x in usage_rows)/3600,done=len(last))
    atomic_write_json(OUT/('pilot.json' if pilot else 'complete.json'),result)
    print('complete',len(last),'peak GiB',result['peak'])




def historical(cells):
    # Seed-zero observed wall components, before any E26 answers.
    wanted = {(c['kind'],c['task'],c['length']):c for c in cells}
    groups = defaultdict(list)
    for folder in ['E18_floors','E18w_wording','E19_decomposition','E20_grid','E21_dense_8b']:
        for x in JsonlLog(ROOT/'results'/folder/'runs.jsonl').rows():
            if x.get('seed')!=0 or x.get('status')!='ok':
                continue
            name = x['method']
            kind = name.split('-')[0]
            key = ('oracle' if kind=='m3t' else kind,x['task'],x['length'])
            if key not in wanted:
                continue
            if kind=='m1':
                if D['kv'] not in name:
                    continue
            elif name!=wanted[key]['m']['name']:
                continue
            t = x.get('timings') or {}
            if t.get('total_s'):
                groups[key].append(max(t['total_s'],t.get('prepare_s',0)))
    estimates = []
    for key,c in wanted.items():
        kind,task,length = key
        ref = key
        if not groups[key]:
            choices = [q for q,g in groups.items() if g and q[0]==kind and q[2]==length and q[1].split(':')[0]==task.split(':')[0]]
            require(choices,'no timing reference '+str(key))
            ref = max(choices,key=lambda q:statistics.mean(groups[q]))
        estimates.append(dict(cell=key,reference=ref,n=len(groups[ref]),seconds=statistics.mean(groups[ref]),target=c['n']))
    scale = len(C['seeds'])/3600
    pilot = scale*C['pilot']*sum(e['seconds'] for e in estimates)
    total = scale*sum(e['seconds']*e['target'] for e in estimates)
    atomic_write_json(OUT/'planning.json',dict(pilot_hours=pilot,total_hours=total,cells=estimates))
    print('Historical row hours, pilot and total',pilot,total,flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','check','pilot','prepare-full','full'],required=True)
    parser.add_argument('--retry-failed',action='store_true')
    args = parser.parse_args()
    full = args.stage in ('prepare-full','full')
    OUT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(ROOT/'logs/e26.lock'),timeout=0):
        if args.stage.startswith('prepare'):
            if full:
                require((OUT/'pilot.json').exists(),'audit pilot first')
            preflight(2,4,5,ROOT)
            build(full)
            cells = plan_for(full,True)
            if not full:
                historical(cells)
            return
        cells = plan_for(full,False)
        if args.stage=='check':
            last = audit(cells,True,JsonlLog(OUT/'runs.jsonl'))
            checked = set()
            for c in cells:
                inst = R.make_method(c['m'])
                require(inst.reader_key(),'reader identity')
                key = c['seed'],c['length'],c['task']
                if key in checked and c['kind']!='m1':
                    continue
                n = len(c['rows'])
                for item,row in zip(examples(c['task'],c['length'],c['seed'],n),c['rows'],strict=True):
                    require(item['seed']==c['seed'] and item['id']==row['id'] and digest(item)==row['digest'],'source drift')
                    if c['kind']=='m1':
                        require(inst.max_new(item)==row['budget'],'answer budget drift')
                checked.add(key)
            print('verified source groups',len(checked),'pilot journal',len(last))
            return
        from pcm.health import classify_failure, interruption_record, EXIT_GPU_LOST
        try:
            run(cells,not full,args.retry_failed)
        except Exception as exc:
            if classify_failure(exc)!='gpu_lost':
                raise
            atomic_write_json(OUT/f'interrupted_{time.time_ns()}.json',interruption_record(exc))
            raise SystemExit(EXIT_GPU_LOST) from exc


if __name__=='__main__':
    main()
