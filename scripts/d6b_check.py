"""Reconcile E29 immutable inputs, outputs and the measured projection."""
import sys, json, statistics as st
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import Counter,defaultdict
from d6b_inputs import *
from pcm.readers.readiness import sha,check
from pcm.runlog import JsonlLog, atomic_write_json


def read(p):return json.loads(p.read_bytes())


def reference():
    from d6a_controls import validate_saved
    p=HOME/'manifest.json'
    rows=read(p)['rows']
    j=JsonlLog(HOME/'runs.jsonl')
    a=list(j.rows())
    check(not j.bad_lines,'reference journal')
    for key in KEYS:
        check(len(validate_saved(a,rows,key,sha(p),sha(ROOT/'configs/d6a_readiness.yaml'),True))==1200,'reference')
    return [x for x in a if x.get('arm')=='native' and x['reader'] in KEYS]


def freeze():
    path=OUT/'manifest.json'
    m=read(path)
    check(m['config']==sha(F) and m['generator']==sha(ROOT/'scripts/d6b_inputs.py') and m['builder']==sha(ROOT/'scripts/d6b_build.py'),'builder drift')
    check(m['reference']==sha(HOME/'runs.jsonl') and m['reference_panel']==sha(HOME/'manifest.json'),'E28 drift')
    check(not m['gaps'] and len(reference())==800,'incomplete references')
    for k in KEYS:check(m['artifacts'][k]==sha(HOME/(k+'.json')),'artifact drift')
    pages=read(OUT/'pages.json')
    check(set(pages)=={x['id'] for x in m['rows']},'page coverage')
    for x in m['rows']:
        check(pages[x['id']]['source']==x['source'],'page identity')
        x['pages']=pages[x['id']]['pages']
    rows=sorted(m['rows'],key=lambda x:(x['k'],x['ordinal'],TASKS.index(x['task'])))
    check(len(rows)==len({x['id'] for x in rows})==2000,'IDs')
    lengths=[]
    for k in LENS:
        for task in TASKS:
            a=[x for x in rows if x['task']==task and x['k']==k]
            check([x['ordinal'] for x in a]==list(range(40)),'stratum')
            if not task.startswith('babilong'):
                check(Counter(x['depth'] for x in a)=={i:4 for i in range(10)},'depth')
                for x in a:
                    n=min(x['readers'][reader]['tokens'] for reader in KEYS)
                    check((1 if k==256 else .95)*k*1024<=n<=k*1024,'generated length')
            for key in KEYS:
                ns=[x['readers'][key]['tokens'] for x in a]
                lengths.append(dict(k=k,task=task,key=key,low=min(ns),median=st.median(ns),high=max(ns),pilot_depth=[x['depth'] for x in a[:5]]))
            if task=='code:CR1':
                b=[x for x in rows if x['task']=='code:CR2@a2' and x['k']==k]
                for x,y in zip(a,b):
                    check(all(x[v]==y[v] for v in ['document','source','order','index']),'code pairing')
    for x in rows:
        check(x['pilot']==(x['ordinal']<5) and sorted(x['order'])==sorted(methods(x['k'])),'schedule')
        if x['k']<=32:check(all(0<v['formatted_reserve']<32768 for v in x['readers'].values()),'fit')
        check(sha(CACHE/(digest(x['id'])+'.json'))==x['file'],'input drift')
    atomic_write_json(OUT/'lengths.json',lengths)
    paths=['scripts/d6b_pages.py','scripts/d6b_adapter.py','scripts/run_d6b.py','scripts/d6b_check.py','scripts/d6a_inputs.py','configs/pcm_text_8b.yaml','configs/d6a_readiness.yaml','configs/d6b_transfer.yaml']
    import subprocess
    tree=subprocess.check_output(['git','ls-tree','HEAD','pcm'],text=True).strip()
    sig=digest(sha(path)+sha(OUT/'pages.json')+tree+''.join(sha(ROOT/p) for p in paths))
    return rows,sig


def grid(rows):
    return {key+'/'+arm+'/'+x['id']:(key,x,arm) for key in KEYS for x in rows for arm in x['order']}


def reconcile(plan,sig,j):
    ok={}
    failed=set()
    # D-086: preserve provenance of the closed pre-amendment prefix only.
    prior='1c028d4076658c56a2dce6a9d795934d774b7788d8c79b03ef6b45c75d14a59f'
    prior86='6554670336cc4a249d0f8ba273e14005d75d38529bd561256574caf0776f9e78'
    prior87='c6d2182cbaf6db7427f79c04d06f447f4b00b7610f8b3e8cf1fbdc1b49d1e28b'
    prefix=0
    if j.path==OUT/'runs.jsonl':
        import hashlib
        check(sig==read(OUT/'freeze.json')['signature'],'E29 signature drift')
        with j.path.open('rb') as stream:
            block=b''.join(stream.readline() for _ in range(643))
            checkpoint=block+b''.join(stream.readline() for _ in range(3970-643))
            before88=checkpoint+b''.join(stream.readline() for _ in range(9501-3970))
        check(hashlib.sha256(block).hexdigest()=='4db827afa0c0fceec9e772ca74b380c2d8b9b1776928a2dafec74115715c4c9f','E29 prefix drift')
        check(hashlib.sha256(checkpoint).hexdigest()=='13974100e5e38c29a6abfaa1f218fc062e47059d931764748f88df2746f3cc8f','E29 prefix drift')
        check(hashlib.sha256(before88).hexdigest()=='d7520ee85fc223c6f1ebfaed0959cce22344d8d6f654fdfac45760816ddeadb3','E29 prefix drift')
        prefix=9501
    for index,r in enumerate(j.rows()):
        uid=r['id']
        expected=sig if index>=prefix else (prior if index<643 else prior86 if index<3970 else prior87)
        check(uid in plan and r['signature']==expected and not r['git_dirty'],'unexpected or changed run '+uid)
        key,x,arm=plan[uid]
        check([r['reader'],r['example'],r['arm'],r['task'],r['k'],r['source'],r['pilot']]==[key,x['id'],arm,x['task'],x['k'],x['source'],x['pilot']],'pair drift')
        check(r['document']==x['document'],'cluster drift')
        check(uid not in ok,'duplicate success '+uid)
        if r['status']=='ok':
            check(r['prompt']==r['prefill'] and r['prompt']+x['reserve']<=32768 and r['new']<=x['reserve'],'token count')
            check(0<=r['score']<=1 and r['ttft_s']>0 and r['wall']>0 and r['peak']>0 and len(r['hits'])==len(x['readers'][key]['spans']),'invalid measurements')
            ok[uid]=r
            failed.discard(uid)
        else:failed.add(uid)
    check(not j.bad_lines,'malformed journal line')
    return ok,failed


def forecast(plan,ok):
    cells=defaultdict(list)
    todo=Counter()
    for uid,(key,x,arm) in plan.items():
        c='/'.join([key,str(x['k']),x['task'],arm])
        if x['pilot']:
            check(uid in ok,'missing pilot '+uid)
            cells[c].append(ok[uid])
        if uid not in ok:todo[c]+=1
    check(len(cells)==280 and all(len(v)==5 for v in cells.values()),'pilot coverage')
    by={}
    for c,a in cells.items():
        v={f:st.mean(x[f] for x in a) for f in ('wall','index_s','cut_s','selection_s','prefill_s','decode_s','ttft_s','warm_s','prompt','new')}
        v.update(peak=max(x['peak'] for x in a),empty=sum(not x['prediction'] for x in a),limit=sum(x['stop']=='limit' for x in a),warm_invalid=sum(not x['warm']['valid'] for x in a),depth=[x['depth'] for x in a],n=5,remaining=todo[c])
        by[c]=v
    h=sum(v['wall']*v['remaining'] for v in by.values())/3600
    loads=list(JsonlLog(OUT/'loads.jsonl').rows())
    load=sum(max([a['loading_s'] for a in loads if a['reader']==k],default=0) for k in KEYS)
    report=dict(cells=by,remaining_hours=h,loading_s=load,forecast_hours=h+load/3600,peak=max(v['peak'] for v in by.values()))
    if not (OUT/'pilot.json').exists():atomic_write_json(OUT/'pilot.json',report)
    print('Forecast hours including reload',round(h+load/3600,2),'peak GiB',report['peak'])
    return report
