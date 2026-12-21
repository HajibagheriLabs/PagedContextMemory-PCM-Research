"""Generate the paired E29 manifest without inference."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from filelock import FileLock
from d6b_inputs import *


def run_group(job):
    # The shared book index and D2 archives publish via fixed temporary names.
    with FileLock(str(ROOT/'logs/e29-init.lock')):
        resources()
    if job[1].startswith('code:'):
        with FileLock(str(ROOT/'logs/e29-code.lock')):
            return cell(job)
    return cell(job)


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    groups=[(k,t,40) for t in TASKS[:-1][::-1] for k in (32,256,16,128,64)]
    groups=groups[::5]+groups[1::5]+groups[2::5]+groups[3::5]+groups[4::5]
    with ProcessPoolExecutor(max_workers=3) as pool:
        cells=list(pool.map(run_group,groups))
    rows=[]
    excluded=[]
    gaps=[]
    rng=random.Random(D['order_seed'])
    for z in cells:
        k,t=z['k'],z['task']
        excluded.extend(dict(r,k=k,task=t) for r in z['excluded'])
        a=z['rows']
        width=2 if t=='code:CR1' else 1
        if len(a)!=40*width:gaps.append([k,t,len(a)//width])
        arms=methods(k)
        for j,x in enumerate(a):
            i=j//width
            if j%width==0:
                if i%len(arms)==0:rng.shuffle(arms)
                p=i%len(arms)
                order=arms[p:]+arms[:p]
            x.update(order=order,pilot=i<5,ordinal=i)
            check(sha(CACHE/(digest(x['id'])+'.json'))==x['file'],'cache drift')
            rows.append(x)
    check(len(rows)==len({x['id'] for x in rows}),'duplicate')
    obj=dict(config=sha(F),generator=sha(ROOT/'scripts/d6b_inputs.py'),builder=sha(Path(__file__)),reference=sha(HOME/'runs.jsonl'),reference_panel=sha(HOME/'manifest.json'),artifacts={a:sha(HOME/(a+'.json')) for a in KEYS},rows=rows,excluded=excluded,gaps=gaps)
    path=OUT/('incomplete.json' if gaps else 'manifest.json')
    if path.exists():check(obj==json.loads(path.read_bytes()),'manifest drift')
    else:atomic_write_json(path,obj)
    print(path,len(rows),len(excluded),gaps,sha(path),flush=True)
    check(not gaps,'incomplete panel')


if __name__=='__main__':
    with FileLock(str(ROOT/'logs/e29.lock'),timeout=0):build()
