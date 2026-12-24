"""Immutable E30 panel, journal audit and cost projection."""
from d6c_inputs import *
from collections import defaultdict
from statistics import mean, median
from d6b_check import read


def freeze(save=False):
    path=OUT/'manifest.json'
    m=read(path)
    key,=KEYS
    check(m['config']==sha(F) and m['generator']==sha(ROOT/'scripts/d6c_inputs.py') and m['builder']==sha(ROOT/'scripts/d6c_build.py'),'construction drift')
    check(not m['gaps'] and m['reference']==sha(HOME/'runs.jsonl') and m['reference_panel']==sha(HOME/'manifest.json') and m['artifacts'][key]==sha(HOME/(key+'.json')),'E28 drift or gaps')
    from d6a_controls import validate_saved
    j=JsonlLog(HOME/'runs.jsonl')
    a=validate_saved(list(j.rows()),read(HOME/'manifest.json')['rows'],key,m['reference_panel'],sha(ROOT/'configs/d6a_readiness.yaml'),True)
    check(len(a)==1200 and not j.bad_lines,'controls')
    rows=sorted(m['rows'],key=lambda x:(x['ordinal'],x['k'],TASKS.index(x['task'])))
    check(len(rows)==len({x['id'] for x in rows})==720,'panel')
    pages=read(OUT/'pages.json')
    check(set(pages)=={x['id'] for x in rows},'page coverage')
    for x in rows:
        meta=pages[x['id']]
        check(meta['source']==x['source'] and set(meta['pages'])=={key},'page identity')
        x['pages']=meta['pages']
    docs={}
    sizes={}
    for k in LENS:
        for task in TASKS:
            group=[x for x in rows if x['task']==task and x['k']==k]
            check([x['ordinal'] for x in group]==list(range(40)) and len({x['source'] for x in group})==40,'stratum '+task)
            check(Counter(x['order'][0] for x in group)=={'native':20,'pt':20} and sum(x['order'][0]=='pt' for x in group[:5]) in (2,3),'order')
            if not task.startswith('babilong'):check(Counter(x['index']%10 for x in group)==dict.fromkeys(range(10),4),'depth')
            counts=[]
            for x in group:
                check(x['reserve']==D['answers'][task]==BUDGET[task] and x['pilot']==(x['ordinal']<5) and sorted(x['order'])==['native','pt'],'protocol')
                check(docs.setdefault(x['source'],x['order'])==x['order'],'shared order')
                n=x['readers'][key]['formatted_reserve']
                check(0<n<=131072 and (task.startswith('babilong') or .95*k*1024<=n<=k*1024),'capacity')
                counts.append(n)
                if save:check(sha(CACHE/(digest(x['id'])+'.json'))==x['file'],'input drift')
            sizes[str(k)+'/'+task]=[min(counts),median(counts),max(counts)]
    names=['configs/d6a_readiness.yaml','configs/pcm_text_8b.yaml','configs/d6b_transfer.yaml','scripts/d6a_inputs.py','scripts/d6b_inputs.py','scripts/d6b_adapter.py','scripts/run_d6b.py','scripts/d6c_check.py','scripts/run_d6c.py','scripts/d6c_adapter.py']
    names.extend(['scripts/d6b_pages.py','scripts/d6c_pages.py','scripts/d6a_controls.py','scripts/d6b_check.py'])
    files={p:sha(ROOT/p) for p in names}
    files.update({p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'pcm').rglob('*.py'))})
    lock=dict(pages=sha(OUT/'pages.json'),manifest=sha(path),files=files,embedder=D['embedder'],sizes=sizes,reader=C['readers'][key],server=C['args'])
    sig=digest(json.dumps(lock,sort_keys=True))
    lock['signature']=sig
    p=OUT/'freeze.json'
    if save and not p.exists():atomic_write_json(p,lock)
    check(read(p)==lock,'E30 signature drift')
    return rows,sig


def grid(rows):
    key,=KEYS
    return {arm+'/'+x['id']:(key,x,arm) for x in rows for arm in x['order']}


def reconcile(plan,sig,j):
    ok={}
    failed=set()
    for y in j.rows():
        uid=y['id']
        check(uid in plan and uid not in ok and y['signature']==sig,'duplicate or unexpected '+uid)
        key,x,arm=plan[uid]
        check(y['arm']==arm and y['example']==x['id'] and y['reader']==key and all(y[a]==x[a] for a in ('task','source','k','document','pilot')),'pair mismatch')
        if y['status']=='failed':
            failed.add(uid)
            continue
        check(y['status']=='ok' and y['prompt']==y['prefill'] and y['cache_hit']==0 and 0<y['new']<=x['reserve'] and y['prompt']+x['reserve']<=131072,'cold tokens')
        if arm=='native':check(y['prompt']+x['reserve']==x['readers'][key]['formatted_reserve'],'full size')
        check(0<=y['score']<=1 and y['cold_s']>0 and y['ttft_s']>0 and y['peak']>0 and y['hits'],'metrics')
        w=y['warm']
        if w['valid']:check(w['output_hash']==y['output_hash'] and w['prefill']+w['cache_hit']==w['prompt']==y['prompt'] and w['cache_hit']>0,'repeat')
        ok[uid]=y
        failed.discard(uid)
    check(not j.bad_lines,'damaged journal')
    return ok,failed


def forecast(plan,ok):
    cells=defaultdict(list)
    todo=Counter()
    for uid,(_,x,arm) in plan.items():
        label=f"{x['k']}/{x['task']}/{arm}"
        if x['pilot']:
            check(uid in ok,'pilot missing '+uid)
            cells[label].append(ok[uid])
        if uid not in ok:todo[label]+=1
    loads=list(JsonlLog(OUT/'loads.jsonl').rows())
    load=max(x['startup_s'] for x in loads)
    stats={}
    for label,g in cells.items():
        check(len(g)==5,'pilot count')
        m={a:mean(x[a] for x in g) for a in ('wall','cold_s','index_s','cut_s','selection_s','prefill_s','decode_s','warm_s','prefill','prompt')}
        m.update(valid=sum(x['warm']['valid'] for x in g),first=sum(x['first'] for x in g),warm_prefill_s=mean(x['warm'].get('prefill_s',0) for x in g),warm_decode_s=mean(x['warm'].get('decode_s',0) for x in g),hits=sum(x['warm'].get('cache_hit',0) for x in g))
        stats[label]=m
    hours=(sum(stats[t]['wall']*n for t,n in todo.items())+(load if todo else 0))/3600
    data=dict(cells=stats,forecast_hours=hours,load_s=load,peak=max(x['peak'] for x in ok.values()),remaining=sum(todo.values()),charged_h=read(OUT/'clock.json')['charged_s']/3600)
    atomic_write_json(OUT/('pilot.json' if len(ok)==180 else 'projection.json'),data)
    print('Remaining hours including reload',round(hours,2),'charged',round(data['charged_h'],2),'peak GiB',data['peak'])
    for k in LENS:
        for a in D['controls']:
            group=[x for x in ok.values() if x['pilot'] and x['k']==k and x['arm']==a]
            print(k,a,'cold / repeat seconds',*[round(mean(x[u] for x in group),3) for u in ('cold_s','warm_s')], 'valid repeats',sum(x['warm']['valid'] for x in group),'/',len(group))
    return data
