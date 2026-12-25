# E30 full-panel integrity checks and logical cold compute estimates.
import sys, math, json, hashlib
from pathlib import Path
from collections import Counter
from statistics import mean
from d6c_check import freeze, grid, reconcile, read, OUT, JsonlLog, ROOT, check, atomic_write_json
from pcm.readers.readiness import locations, C
from pcm import cost


def causal(t, span):
    n = min(t, span)
    return n*(n+1)//2 + (t-n)*n


def main():
    panel, sig = freeze()
    plan = grid(panel)
    ok, failed = reconcile(plan, sig, JsonlLog(OUT/'runs.jsonl'))
    prefix = read(OUT/'pilot_audit/prefix.json')
    for name,n in prefix['counts'].items():
        with (OUT/name).open('rb') as f:
            h = hashlib.sha256(b''.join(next(f) for _ in range(n))).hexdigest()
        check(h == prefix['sha256'][name], name)
    loads = {r['id']:r for r in JsonlLog(OUT/'loads.jsonl').rows()}
    starts = list(JsonlLog(OUT/'attempts.jsonl').rows())
    check(not failed and len(ok)==len(starts)==len({x['attempt'] for x in starts})==1440,'coverage')
    for x,y in zip(starts,ok.values()):
        check(x['status']=='started' and all(x[k]==y[k] for k in x if k!='status'),'attempt')
        load = loads[y['load']]
        check(not y['git_dirty'] and load['git_commit']==y['git_commit'] and load['signature']==sig,'load')
        w = y['warm']
        check(w['prefill']+w['cache_hit']==w['prompt']==y['prompt'] and w['cache_hit']>0,'reuse')
        check(w['valid']==(y['output_hash']==w['output_hash']),'repeat')
    for x in panel:
        check([a['arm'] for a in starts if a['example']==x['id']]==x['order'],'order')
    key = next(iter(ok.values()))['reader']
    cfg = C['readers'][key]
    sys.path.insert(0,str(ROOT/'third_party/llama.cpp/b11681-src/llama.cpp-b11681/gguf-py'))
    from gguf import GGUFReader
    gg = GGUFReader(str(locations(cfg)[0]))
    params = sum(math.prod(map(int,t.shape)) for t in gg.tensors)
    heads = int(gg.fields['gemma3.attention.head_count'].contents())
    width = heads*cfg['geometry'][2]
    layers = cfg['geometry'][0]
    glob = layers//cfg['global_every']
    ec = cost.reader_config('embedder')
    documents = Counter(x['source'] for x in panel)
    def measure(y):
        t = y['prompt']+y['new']
        edges = glob*causal(t,t)+(layers-glob)*causal(t,cfg['sliding'])
        reader = 2*params*t+4*width*edges
        n = plan[y['id']][1]['readers'][key]['tokens']
        ingest = cost.ingest_flops(ec,n) if y['arm']=='pt' else 0
        return reader,ingest,reader+ingest,reader+ingest/documents[y['source']]
    data = {}
    for k in (64,128):
        for arm in ('native','pt'):
            group = [x for x in ok.values() if x['k']==k and x['arm']==arm]
            data[str(k)+'/'+arm] = dict(zip(('reader','ingest','cold','amortized'),map(mean,zip(*map(measure,group)))))
    atomic_write_json(OUT/'compute.json',dict(signature=sig,parameters=params,width=width,global_layers=glob,span=cfg['sliding'],flops=data))
    print(params,width,glob,data)


if __name__=='__main__':
    main()
