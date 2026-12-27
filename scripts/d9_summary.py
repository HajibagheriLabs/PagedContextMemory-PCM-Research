# Rebuild the local synthesis from the frozen results.
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_d9 as d

ROOT=d.ROOT
OUT=ROOT/'results/D9_local'
FIG=OUT/'figures'
NL=chr(10)


def read(path):
    return json.loads((ROOT/path).read_bytes())


def interval(values):
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(d.C['bootstrap']['seed'])
    draws=rng.choice(x,(d.C['bootstrap']['draws'],len(x))).mean(axis=1)
    return [float(x.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def replication():
    cells=d.plan_for(True,False)
    log=d.JsonlLog(d.OUT/'runs.jsonl')
    rows=d.audit(cells,False,log)
    d.require(len(rows)==19500 and all(r['status']=='ok' for r in rows.values()),'coverage')
    pilot={k for c in cells for k in d.ids(c,True)}
    d.require({k for k,r in rows.items() if r['pilot']}==pilot,'pilot mismatch')
    groups={}
    for c in cells:
        g=groups.setdefault((c['seed'],c['length'],c['task']),{})
        g[c['kind']]=[rows[k] for k in d.ids(c,False)]
    results=[]
    for (seed,length,task),g in groups.items():
        for kind,other in g.items():
            if kind=='pt':
                continue
            pt=g['pt'][:len(other)]
            ids=lambda seq:[x['example_id'] for x in seq]
            d.require(ids(pt)==ids(other),'pair mismatch')
            a,b=[[r['score'] for r in seq] for seq in (pt,other)]
            results.append(dict(seed=seed,length=length,task=task,against=kind,n=len(a),
                                pt=interval(a),other=interval(b),delta=interval(np.subtract(a,b))))
    return dict(pairs=results,attempts=sum(1 for _ in log.rows()),pilot=len(pilot),
                successes=len(rows),complete=read('results/E26_seeds/complete.json'))


LENGTHS=['8k','16k','32k','64k','128k','256k','512k','1M']


def curve(grid,tasks,method):
    series={}
    for length in LENGTHS:
        rows=[grid[t].get(method,{}).get(length) for t in tasks]
        if all(rows) and all(r.get('accuracy') is not None for r in rows):
            series[length]=[float(np.mean([r[k] for r in rows])) for k in ('accuracy','prompt_tokens')]
    return series


def figures(a,b,dense):
    FIG.mkdir(parents=True,exist_ok=True)
    core=a['core']
    series={}
    for m in sorted({k.split()[0] for k in a['cost']}):
        series[m]=curve(a['grid'],core,m)
    series['M1']={}
    for length,kv in [('64k','f16'),('128k','q8_0')]:
        sub=[dense['cells'][f'{length} {t} {kv}'] for t in core]
        series['M1'][length]=[float(np.mean([r[k] for r in sub])) for k in ('accuracy','prompt')]
    pair={}
    for reader,m in [('4b','P-T'),('4b-2507','M1n'),('4b-2507','P-T')]:
        pair[reader+' '+m]=curve(b['panels'][reader]['grid'],core,m)
    for grid in (series,pair):
        d.require(all(grid.values()),'empty plot series')
    for name,lines in [('headline',series),('pair',pair)]:
        fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
        for i,ax in enumerate(axes):
            for j,(key,data) in enumerate(lines.items()):
                x=[LENGTHS.index(k) for k in data]
                y=[v[i]*(100 if not i else .001) for v in data.values()]
                ax.plot(x,y,marker='os^DPXv'[j],label=key,alpha=.85)
            ax.grid(alpha=.2)
            ax.set_ylabel(['Accuracy (%)','Prompt (k tokens)'][i])
            ax.set_xticks(range(8),LENGTHS)
        axes[0].legend(ncol=4,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.34))
        axes[1].set_xlabel('Source length · nine-task mean · measured markers only')
        fig.savefig(FIG/(name+'.png'),dpi=160)
        plt.close(fig)
    sizes=['1p7b','4b','8b','14b']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for fam in ('S2','BABILong'):
        ax.plot([b['screens'][s][fam]['window'] for s in sizes],'o-',label=fam)
    ax.plot([b['budgets'][s] for s in sizes],'s--',label='B*')
    ax.set_ylabel('Effective budget (tokens)')
    ax.legend()
    for i,s in enumerate(sizes):
        e=b['h12'][s]['pooled']
        bx.plot([i,i],[100*e['lo'],100*e['hi']],color='teal',lw=2)
        bx.scatter(i,100*e['diff'],color='teal')
    bx.axhline(-5,color='firebrick',ls='--')
    bx.set_ylabel('P-T minus dense (points, 95% CI)')
    for axis in (ax,bx):
        axis.set_xticks(range(4),['1.7B','4B','8B','14B'])
        axis.grid(alpha=.2)
    fig.savefig(FIG/'ladder.png',dpi=160)
    plt.close(fig)
    return dict(headline=series,pair=pair)


def fmt(x):
    return '%.2f [%.2f, %.2f]'%tuple(100*v for v in x)


def tables(rep,a):
    t=['# E26 by seed','', 'Percent correct and paired differences in points. Within each task, 10,000 seed-zero document bootstrap draws give marginal 95% intervals. M1 uses only the first 30 matched IDs.','',
       '|Seed|Source|Task|Against|N|P-T|Comparator|Difference|','|---|---|---|---|---:|---:|---:|---:|']
    for r in rep['pairs']:
        t.append('|'+'|'.join([str(r[k]) for k in ('seed','length','task','against','n')]+[fmt(r[k]) for k in ('pt','other','delta')])+'|')
    t+=['','## D4 cost by method','', 'Per question, separate index work per document. Device peaks are shared pilot envelopes (19.68 GiB grid, 17.40 decomposition), unavailable per individual query. See [D4](../../reports/D4_extension_8b.md).','',
        '|Cell|Prompt tokens|Seconds|Reader TFLOP|Index TFLOP/doc|','|---|---:|---:|---:|---:|']
    for k,v in a['cost'].items():
        if k.split()[1] in ('128k','256k','1M'):
            t.append('|%s|%.0f|%.2f|%.2f|%s|'%(k,v['prompt_tokens'],v['seconds'],v['reader_flops']/1e12,'—' if v['ingest_flops_per_doc'] is None else round(v['ingest_flops_per_doc']/1e12,2)))
    t+=['','## E29 at 256K · P-T minus truncation','',
        '|Reader|Family|N|Prompt token change [95%]|Cold seconds change [95%]|','|---|---|---:|---:|---:|']
    import csv
    with (ROOT/'results/E29_transfer/contrasts.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['k']=='256' and r['comparator']=='m0' and r['group'] in ('S1','S2'):
                ci=lambda k:'%.3f [%.3f, %.3f]'%tuple(float(r[k+'_'+s]) for s in ('delta','lo95','hi95'))
                t.append('|%s|%s|%s|%s|%s|'%(r['reader'],r['group'],r['n'],ci('prompt'),ci('cold_s')))
    return NL.join(t)+NL


def main():
    rep=replication()
    folders=['D1_bridge','D2_code_suite','D3_readers','D4_extension_8b','E21_dense_8b','D6_readers','E24_graph','E25_demand','E28_readiness','E29_transfer','E30_native']
    data={f:read('results/'+f+'/summary.json') for f in folders}
    a=data['D4_extension_8b']
    plots=figures(a,data['D6_readers'],data['E21_dense_8b'])
    evidence={}
    for i in [*range(15,27),28,29,30]:
        paths=sorted((ROOT/'results').glob(f'E{i}*/*.jsonl'))
        evidence[str(i)]={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    register={}
    for line in (ROOT/'reports/D9_local.md').read_text(encoding='utf8').splitlines():
        if line.startswith('|H'):
            key,original,revision=line.strip('|').split('|')
            register[key]=dict(original=original,revision=revision)
    d.require(set(register)=={f'H{i}' for i in range(1,17)},'endpoint coverage')
    record=dict(endpoints=register,evidence=evidence,plots=plots,replication=rep,panels=data,
                readiness='reports/D6a_readiness.md',original_G8=False,D073_G8=False)
    (OUT/'tables.md').write_text(tables(rep,a),encoding='utf8')
    d.atomic_write_json(OUT/'summary.json',record)
    print('verified',rep['successes'],len(rep['pairs']),{k:list(v) for k,v in plots['headline'].items()})


if __name__=='__main__':
    main()
