"""E29 analysis. Only a reconciled 11,200-answer panel can issue H15 results."""
import sys,csv,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from d6b_check import *
from d3_summary import chance
from d6a_inputs import Q,load_task_config

FAMILIES={'S1':TASKS[:1],'S2':TASKS[1:3],'BABILong':TASKS[3:8],'CR1':TASKS[8:9],'CR2':TASKS[9:]}
GRID=[8]+LENS


def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def ci(a):
    return list(map(float,np.quantile(a,[.025,.975,.0125,.9875])))


def family_floor(tasks):
    tc,cc=load_task_config(),Q.load_code_config()
    return max(.30,2*st.mean(chance(t.split('@')[0],tc,cc) for t in tasks))


def reach(values,floor):
    a=np.asarray(values)
    threshold=np.maximum(floor,.9*a[...,0])
    fail=np.concatenate([(a[...,0]<floor)[...,None],a[...,1:]<threshold[...,None]-1e-12],axis=-1)
    return np.where(fail.any(axis=-1),fail.argmax(axis=-1),len(GRID))


def draws(documents,strata,rng,n=10000):
    # One draw per source stratum, shared by all arms, questions and readers.
    check(len(documents)==len(set(documents)),'duplicate document within task')
    chunks=[]
    for label in sorted(set(strata)):
        pos=np.flatnonzero(np.asarray(strata)==label)
        chunks.append(rng.choice(pos,(n,len(pos)),replace=True))
    return np.concatenate(chunks,axis=1)


def evaluate(rows,ok):
    ref=reference()
    baseline=read(HOME/'manifest.json')['rows']
    items={}
    rng=np.random.default_rng(0)
    samples={}
    data={}
    for k in GRID:
        for t in TASKS:
            group=[x for x in (baseline if k==8 else rows) if x['task']==t and (k==8 or x['k']==k)]
            check(len(group)==40,'task size')
            docs=tuple(x['document'] for x in group)
            if (k,docs) not in samples:
                samples[k,docs]=draws(docs,[x.get('repo') or t for x in group],rng)
            items[k,t]=samples[k,docs]
            for key in KEYS:
                for arm in (['native'] if k==8 else methods(k)):
                    if k==8:
                        by={x['example_id']:x for x in ref if x['reader']==key}
                        a=[by[x['id']] for x in group]
                    else:a=[ok[key+'/'+arm+'/'+x['id']] for x in group]
                    data[key,k,t,arm]=a
    curves=[]
    costs=[]
    comparisons=[]
    results={}
    signals={}
    for (key,k,t,arm),a in data.items():
        sc=np.array([x['score'] for x in a])
        signals[key,k,t,arm]=(float(sc.mean()),sc[items[k,t]].mean(axis=1))
        row=dict(reader=key,k=k,task=t,arm=arm,n=len(a),accuracy=float(sc.mean()),prompt=st.mean(x['prompt'] for x in a),generated=st.mean(x['new'] for x in a),recall=None,all_hit=None,n_hit=None,accuracy_given_hit=None,accuracy_given_miss=None)
        if k!=8:
            hit=[x['score'] for x in a if x['all_hit']]
            miss=[x['score'] for x in a if not x['all_hit']]
            row.update(recall=st.mean(x['recall'] for x in a),all_hit=len(hit)/40,n_hit=len(hit),accuracy_given_hit=st.mean(hit) if hit else None,accuracy_given_miss=st.mean(miss) if miss else None)
            cost=dict(reader=key,k=k,task=t,arm=arm,n=len(a),warm_valid=sum(x['warm']['valid'] for x in a))
            for field in ('cold_s','index_s','cut_s','selection_s','ttft_s','prefill_s','decode_s','new','prompt','peak','warm_s'):
                vals=[x[field] for x in a if field!='warm_s' or x['warm']['valid']]
                for tag,fn in [('mean',np.mean),('median',np.median),('p95',lambda v:np.percentile(v,95))]:
                    cost[field+'_'+tag]=float(fn(vals)) if vals else None
            costs.append(cost)
        curves.append(row)
    def estimate(key,k,tasks,arm,field):
        points=[]
        sims=[]
        for t in tasks:
            v=np.array([x[field] for x in data[key,k,t,arm]])
            points.append(v.mean())
            sims.append(v[items[k,t]].mean(axis=1))
        return float(np.mean(points)),np.mean(sims,axis=0)
    def accuracy(key,k,tasks,arm):
        vals=[signals[key,k,t,arm] for t in tasks]
        return float(np.mean([v[0] for v in vals])),np.mean([v[1] for v in vals],axis=0)
    def contrast(key,k,label,tasks,other):
        row=dict(reader=key,k=k,group=label,n=40*len(tasks),comparator=other)
        for field in ['score','prompt','cold_s','index_s','new']:
            a,ab=estimate(key,k,tasks,'pt',field)
            b,bb=estimate(key,k,tasks,other,field)
            row[field+'_delta']=a-b
            for tag,v in zip(('lo95','hi95','lo975','hi975'),ci(ab-bb)):row[field+'_'+tag]=v
            if field in ('prompt','cold_s'):
                row[field+'_saving']=1-a/b
                for tag,v in zip(('lo95','hi95','lo975','hi975'),ci(1-ab/bb)):row[field+'_saving_'+tag]=v
        comparisons.append(row)
        return row
    for key in KEYS:
        families={}
        for name,tasks in FAMILIES.items():
            for k in LENS:
                for other in methods(k):
                    if other!='pt':contrast(key,k,name,tasks,other)
            values=[accuracy(key,k,tasks,'pt' if k!=8 else 'native') for k in GRID]
            pts=[v[0] for v in values]
            floor=family_floor(tasks)
            fail=int(reach(pts,floor))
            samples_fail=reach(np.stack([v[1] for v in values],axis=1),floor)
            dist={str(k):float(np.mean(samples_fail==i)) for i,k in enumerate(GRID+['none'])}
            pair=next(x for x in comparisons if x['reader']==key and x['k']==256 and x['group']==name and x['comparator']=='m0')
            families[name]=dict(floor=floor,threshold=max(floor,.9*pts[0]),values=pts,native=[accuracy(key,k,tasks,'native')[0] for k in GRID[:3]],
                first_miss=GRID[fail] if fail<len(GRID) else None,achieved=GRID[fail-1] if fail else None,first_miss_probability=dist,
                reach=fail==len(GRID),lower_positive=pair['score_lo95']>0,sensitivity_positive=pair['score_lo975']>0)
        for t in TASKS:
            for other in ('m0','forced','evidence'):contrast(key,256,t,[t],other)
        passing=[f for f,v in families.items() if v['reach']]
        results[key]=dict(families=families,weak=len(passing)>=3 and 'BABILong' in passing and bool({'CR1','CR2'}&set(passing)),strong=len(passing)==len(families))
    save('curves',curves)
    save('costs',costs)
    save('contrasts',comparisons)
    verdict={level:all(results[key]['families'][f]['reach'] and results[key]['families'][f][level] for key in KEYS for f in ('S1','S2')) for level in ('lower_positive','sensitivity_positive')}
    atomic_write_json(OUT/'summary.json',dict(readers=results,h15=verdict))
    return results,verdict,comparisons,curves


def plot(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharey=True,constrained_layout=True)
    for i,(key,name) in enumerate(zip(KEYS,['GLM-4-9B-0414','Qwen3-8B'])):
        for j,f in enumerate(['S1','S2']):
            a=axes[i,j]
            v=results[key]['families'][f]
            a.plot(range(3),v['native'],'o-',color='#3d536c',label='Native')
            a.plot(range(1,6),v['values'][1:],'s-',color='#037966',label='P-T')
            a.axhline(v['threshold'],ls='--',color='#bb5400',label=f"ECL90 {v['threshold']:.2%}")
            a.axhline(v['floor'],ls=':',color='#757575',label='Absolute floor')
            a.set(ylim=(-.04,1.06),title=f"{name}   {f}   n={40 if j==0 else 80} per point")
            a.set_xticks(range(6),[str(k)+'K' for k in GRID])
            a.grid(axis='y',alpha=.16)
            if j==0:a.set_ylabel('Accuracy')
            a.legend(fontsize=8,ncol=2,loc='lower left')
    fig.savefig(OUT/'reach.png',dpi=180)
    plt.close(fig)


def diagnostics(curves):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),sharey=True,layout='constrained')
    y=np.arange(len(TASKS))
    for ax,key,name in zip(axes,KEYS,['GLM-4-9B-0414','Qwen3-8B']):
        values={(r['task'],r['arm']):r['accuracy'] for r in curves if r['reader']==key and r['k']==256}
        for arm,label,offset,color,marker in [('pt','P-T',-.18,'#007868','o'),('forced','Forced',0,'#ba5000','s'),('evidence','Evidence only',.18,'#34476b','^')]:
            ax.scatter([100*values[t,arm] for t in TASKS],y+offset,label=label,color=color,marker=marker,s=34)
        ax.set(title=name,xlim=(-4,104),xlabel='Accuracy at 256K (%)',ylim=(9.6,-.6))
        ax.set_yticks(y,['S1','S2 multi-key','S2 multi-value','qa1','qa2','qa3','qa4','qa5','CR1','CR2'])
        ax.set_axisbelow(True)
        ax.grid(alpha=.2)
    fig.suptitle('Retrieval diagnostics  /  40 matched questions per task')
    axes[1].legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    fig.savefig(OUT/'diagnostics.png',dpi=180)
    plt.close(fig)


def report(results,verdict,comp,curves,records=None):
    lines=['# D6b · Transfer to GLM','','H15 requires all four reach tests and four positive paired lower bounds at 256K. '
           f"Joint result {verdict['lower_positive']}. Two-claim sensitivity {verdict['sensitivity_positive']}.",'',
           'Only S1 and S2 enter this conjunction. Historical Q8 weights are excluded. The contrasts are within reader. '
           'The grid records nominal source lengths. See lengths.json for the actual counts and manifest.json for exclusions.', '',
           '![Native and paged accuracy](../results/E29_transfer/reach.png)','',
           'Intervals use 10,000 paired document draws with seed 0 and fixed task weights. Code pairs share repository-stratified draws. '
           'First-failure frequencies in summary.json recompute the reference threshold on each draw. Intervals condition on this sample design. '
           'The H7 breadth readings apply to the five frozen families. Treat BABILong breadth descriptively because of E28 no-context flags.']
    # The written interpretation applies only to this audited journal.
    if records and sha(OUT/'runs.jsonl')=='2c1e05ce5b1d0facc7ea263c11a6592796f705dbaa116e0f7d583eec34928636':
        lines[2:2]=[(OUT/'interpretation.md').read_text('utf8').strip(),'']
    for key in KEYS:
        z=results[key]
        lines.extend(['',f'## {key}', '',f"H7 weak {z['weak']}. H7 strong {z['strong']}.",'',
            '| Family | 8K | Threshold | Last passing K | First miss K | Reach | Positive lower 95% | Positive lower 97.5% |',
            '|---|---:|---:|---:|---:|---|---|---|'])
        for f,v in z['families'].items():
            lines.append(f"| {f} | {v['values'][0]:.2%} | {v['threshold']:.2%} | {v['achieved']} | {v['first_miss']} | {v['reach']} | {v['lower_positive']} | {v['sensitivity_positive']} |")
        lines.extend(['','### 256K paired differences','','P-T minus comparator. Savings use one minus the ratio of means. Cold time includes document processing, indexing, selection and decoding.', '',
            '| Group | Comparator | n | Accuracy difference [95%] | 97.5% interval | Prompt saving | Cold seconds difference | Index seconds difference |',
            '|---|---|---:|---:|---:|---:|---:|---:|'])
        for x in comp:
            if x['reader']==key and x['k']==256:
                lines.append(f"| {x['group']} | {x['comparator']} | {x['n']} | {x['score_delta']:+.2%} [{x['score_lo95']:+.2%}, {x['score_hi95']:+.2%}] | [{x['score_lo975']:+.2%}, {x['score_hi975']:+.2%}] | {x['prompt_saving']:+.2%} | {x['cold_s_delta']:+.3f} | {x['index_s_delta']:+.3f} |")
        lines.extend(['','### Retrieval diagnostics at 256K','','| Task | P-T | Mean span recall | All found | Accuracy on hit | Accuracy on miss | Forced | Evidence |','|---|---:|---:|---:|---:|---:|---:|---:|'])
        def pct(v):return '—' if v is None else f'{v:.1%}'
        for t in TASKS:
            a={x['arm']:x for x in curves if x['reader']==key and x['k']==256 and x['task']==t}
            p=a['pt']
            vals=[p[v] for v in ('accuracy','recall','all_hit','accuracy_given_hit','accuracy_given_miss')]+[a[v]['accuracy'] for v in ('forced','evidence')]
            lines.append('| '+t+' | '+' | '.join(map(pct,vals))+' |')
    lines.extend(['','See curves.csv, contrasts.csv and costs.csv for task breakdowns, logical tokens and timing. Warm results require identical output and observed reuse. An empty conditional group is undefined.'])
    if records:
        lines.extend(['','### Forced-recall exceptions (D-086)', '',
                      'Forced scores include equal-margin windows when whole gold units exceed the budget. The sensitivity below excludes those IDs from both sides of the paired comparison.'])
        affected=set()
        for r in records.values():
            if r.get('forced_fallback'):
                affected.add((r['reader'],r['task']))
                lines.append(f"- {r['id']} used {r['source_tokens']} source tokens, margin {r['margin']}. Gold units required {r['gold_unit_cost']}.")
        for key,task in sorted(affected):
            keep=[r for r in records.values() if r['reader']==key and r['task']==task and r['arm']=='forced' and not r.get('forced_fallback')]
            if keep:
                delta=sum(records[key+'/pt/'+r['example']]['score']-r['score'] for r in keep)/len(keep)
                lines.append(f'- {key} {task} whole-unit P-T minus forced {delta:+.2%} (n={len(keep)}).')
            else:lines.append(f'- {key} {task} whole-unit contrast unavailable.')
    from pcm.runlog import atomic_write_text
    atomic_write_text(ROOT/'reports/D6b_transfer.md','\n'.join(lines)+'\n')


def main():
    rows,sig=freeze()
    plan=grid(rows)
    ok,failed=reconcile(plan,sig,JsonlLog(OUT/'runs.jsonl'))
    check(not failed and len(ok)==len(plan)==11200,'incomplete E29 panel')
    from pcm.eval import metrics
    for x in rows:
        ex=read(CACHE/(digest(x['id'])+'.json'))
        for key in KEYS:
            for arm in x['order']:
                r=ok[key+'/'+arm+'/'+x['id']]
                check(metrics.score(r['prediction'],ex)==r['score'],'score mismatch')
    results,verdict,comp,curves=evaluate(rows,ok)
    plot(results)
    diagnostics(curves)
    report(results,verdict,comp,curves,ok)
    print(verdict)


if __name__=='__main__':main()
