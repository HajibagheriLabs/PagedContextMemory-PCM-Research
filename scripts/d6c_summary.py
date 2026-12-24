"""E30 paired cold inference and cache diagnostics. No inference or model loading."""
from d6c_check import *
from d6b_summary import draws
import csv, numpy as np
from pcm.eval import metrics


def table(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)


def interval(a):
    return [float(v) for v in np.quantile(a,[.025,.975,.0125,.9875])]


def compare(a,b,indices):
    # Paired means with the same sampled document indices on both sides.
    left,right=np.asarray(a,float),np.asarray(b,float)
    samples=np.stack([left[indices].mean(1),right[indices].mean(1)],axis=1)
    return np.array([left.mean(),right.mean()]),samples


def result(k,label,metric,y,z,n):
    a,b=y
    lo,hi,slo,shi=interval(z[:,1]-z[:,0])
    return dict(k=k,task=label,metric=metric,n=n,native=float(a),pt=float(b),delta=float(b-a),lo=lo,hi=hi,lo975=slo,hi975=shi,
                saving=float(1-b/a) if a and metric!='score' else None)


def audit(ok):
    attempts=list(JsonlLog(OUT/'attempts.jsonl').rows())
    end={x['attempt']:x for x in JsonlLog(OUT/'runs.jsonl').rows()}
    check(set(end)<={x['attempt'] for x in attempts},'unlogged attempt')
    rows=[]
    for x in attempts:
        r=end.get(x['attempt'],{})
        rows.append(dict(id=x['id'],attempt=x['attempt'],load=x['load'],status=r.get('status','interrupted'),error=r.get('kind',''),repeat=r.get('warm',{}).get('reason','unavailable'),resolved=x['id'] in ok))
    if rows:table('audit.csv',rows)
    return Counter(x['status'] for x in rows)


def pairs(rows,ok):
    by=defaultdict(list)
    for x in rows:
        if not all(a+'/'+x['id'] in ok for a in D['controls']):continue
        p=CACHE/(digest(x['id'])+'.json')
        check(sha(p)==x['file'],'cached input changed')
        source=read(p)
        a,b=[ok[t+'/'+x['id']] for t in D['controls']]
        for r in (a,b):check(metrics.score(r['prediction'],source)==r['score'],'score drift')
        by[x['k'],x['task']].append((x,a,b))
    return by


def analyze(by,n):
    rng=np.random.default_rng(D['bootstrap']['seed'])
    stats=[]
    recalls=[]
    for k in LENS:
        cache={}
        aggregate=defaultdict(list)
        for task in TASKS:
            g=by[k,task]
            check(len(g)==n,'missing pairs')
            def sample(group):
                docs=tuple(x['source'] for x,a,b in group)
                if docs not in cache:cache[docs]=draws(docs,[x['repo'] or task for x,a,b in group],rng,D['bootstrap']['draws'])
                return cache[docs]
            idx=sample(g)
            for metric in ('score','prompt','cold_s','index_s','warm_s'):
                valid=[r for r in g if all(h['warm']['valid'] for h in r[1:])] if metric=='warm_s' else g
                if not valid:continue
                # Restrict the same cluster draws for the paired warm subset.
                if metric=='warm_s':
                    mask=np.array([all(h['warm']['valid'] for h in r[1:]) for r in g])
                    counts=mask[idx].sum(1)
                    if not counts.min():continue
                    y=np.array([[a[metric],b[metric]] for _,a,b in g])
                    point=y[mask].mean(0)
                    sampled=(y*mask[:,None])[idx].sum(1)/counts[:,None]
                else:
                    point,sampled=compare([a[metric] for _,a,b in g],[b[metric] for _,a,b in g],idx)
                stats.append(result(k,task,metric,point,sampled,len(valid)))
                aggregate[metric].append((task,point,sampled,len(valid)))
            for tag,part in [('all',g),('all_hit',[r for r in g if r[2]['all_hit']]),('miss',[r for r in g if not r[2]['all_hit']])]:
                recalls.append(dict(k=k,task=task,condition=tag,n=len(part),recall=mean(b['recall'] for _,a,b in part) if part else None,accuracy=mean(b['score'] for _,a,b in part) if part else None))
        for metric,vals in aggregate.items():
            for name,tasks in [('panel',TASKS),('G6',TASKS[:-1])]:
                sub=[v for v in vals if v[0] in tasks]
                if len(sub)==len(tasks):stats.append(result(k,name,metric,np.mean([v[1] for v in sub],0),np.mean([v[2] for v in sub],0),sum(v[3] for v in sub)))
    return stats,recalls


def costs(ok,rows):
    out=[]
    docs=Counter((x['k'],x['source']) for x in rows)
    for k in LENS:
        for arm in D['controls']:
            group=[r for r in ok.values() if r['k']==k and r['arm']==arm]
            for mode in ('cold','repeat'):
                pairs=[(r,r if mode=='cold' else r['warm']) for r in group]
                valid=[(r,y) for r,y in pairs if y.get('valid',True)]
                wall=[r['cold_s'] if mode=='cold' else y['wall'] for r,y in valid]
                row=dict(k=k,arm=arm,regime=mode,n=len(valid),excluded=len(group)-len(valid),reasons=dict(Counter(y.get('reason') for _,y in pairs if not y.get('valid',True))))
                for key in ('prefill','cache_hit','prefill_s','decode_s','ttft_s','new','prompt'):
                    row[key]=mean(y[key] for r,y in valid) if valid else None
                row.update(median=median(wall) if wall else None,p95=float(np.percentile(wall,95)) if wall else None,peak_gib=max((y['peak'] for r,y in pairs),default=None),host_gib=max((y['host']/2**30 for r,y in pairs),default=None),index=mean(r['index_s'] for r in group) if mode=='cold' else 0,amortized=mean((r['cut_s']+r['index_s'])/docs[k,r['source']] for r in group) if mode=='cold' else 0)
                out.append(row)
    return out


def report(stats,recalls,cost,attempts,pilot):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tag='pilot' if pilot else 'native'
    folder='../results/E30_native/'
    primary=next(r for r in stats if r['metric']=='score' and r['task']=='panel' and r['k']==128)
    verdict='Pending full coverage' if pilot else ('Supported' if primary['lo']>0 else 'Unsupported')
    lines=['# D6c · Gemma inside its native window','',f'**H16 — {verdict}.** The primary endpoint is the equal-task cold accuracy difference at 128K. Only a strictly positive lower 95% bound demonstrates superiority. Intervals spanning zero leave direction uncertain. The 97.5% interval gives the conservative sensitivity check. The 64K panel is descriptive.', '', 'Gemma 3 12B IT with Q6_K weights and Q8_0 keys and values uses its native local/global attention in both arms. N0-G sees every formatted token. P-T selects a 16,384-token budget. CR2 remains in the nine-task panel despite the E28 floor miss. The G6 subset excludes it. Document resampling uses 10,000 draws with seed 0 within task and repository, keeping shared code questions together.', '',f'Attempts by outcome {dict(attempts)}. [Audit]({folder}audit.csv) · [Input IDs and exclusions]({folder}manifest.json) · [Lengths and pins]({folder}freeze.json) · [Loads]({folder}loads.jsonl)','']
    for metric,title in [('score','Cold accuracy'),('prompt','Logical prompt tokens'),('cold_s','Cold seconds including ingestion'),('warm_s','Valid paired repeat seconds')]:
        lines.extend(['## '+title,'','| K | Task | Pairs | N0-G | P-T | P-T minus N0-G | 95% | 97.5% | Savings |','|---|---|---:|---:|---:|---:|---|---|---:|'])
        fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
        for k,ax in zip(LENS,axes):
            data=[r for r in stats if r['metric']==metric and r['k']==k]
            for r in data:
                saving='—' if r['saving'] is None else f"{r['saving']:.2%}"
                lines.append(('| {k} | {task} | {n} | {native:.4f} | {pt:.4f} | {delta:+.4f} | [{lo:.4f}, {hi:.4f}] | [{lo975:.4f}, {hi975:.4f}] | '+saving+' |').format(**r))
            for i,r in enumerate(data):
                color='#006e69' if r['task']=='panel' else '#375995'
                ax.plot([r['lo'],r['hi']],[i,i],color=color,lw=2)
                ax.scatter(r['delta'],i,color=color,s=30)
            ax.set_yticks(range(len(data)),[r['task'].split(':')[-1] for r in data]);ax.invert_yaxis()
            ax.axvline(0,color='.5',ls='--');ax.set_title(f'{k}K');ax.set_xlabel('P-T minus N0-G with paired 95% intervals')
        fig.suptitle(title)
        fig.savefig(OUT/(metric+'.png'),dpi=160);plt.close(fig)
        lines.extend(['',f'![{title}]({folder}{metric}.png)','',f'[Source rows]({folder}runs.jsonl) paired on example and document. [Estimates]({folder}contrasts.csv) filtered to {metric}.',''])
        for r in data:
            if r['task']=='panel':
                direction='higher' if r['lo']>0 else 'lower' if r['hi']<0 else 'uncertain in direction'
                lines.extend([f'At 128K this estimate is {direction} for P-T.',''])
    lines.extend(['## Evidence and system cost','','[Recall and conditional accuracy]('+folder+'recall.csv) · [Detailed timing, memory and failures]('+folder+'costs.csv)','', 'Recall groups are descriptive. Repeats require identical output tokens and positive cache reuse. Missing or invalid repeats do not change cold scores. A paired warm interval is omitted if a resample has no valid pairs. Ingestion amortization divides cutting plus embedding time by actual questions on that document. This is an estimate. Each measured cold query pays full cost. TTFT in the cost file starts at server submission. FLOPs are unmeasured.','', '| K | Arm | Regime | Valid | Excluded | Median s | p95 s | Mean prefill | Mean cached | Peak GiB | Host GiB | Index s | Amortized s |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in cost:lines.append('| '+' | '.join(str(round(v,3)) if isinstance(v,float) else str(v) for v in [r[a] for a in ('k','arm','regime','n','excluded','median','p95','prefill','cache_hit','peak_gib','host_gib','index','amortized')])+' |')
    lines+=['','| K | Task | Recall group | N | Mean recall | Accuracy |','|---|---|---|---:|---:|---:|']
    for r in recalls:lines.append('| {k} | {task} | {condition} | {n} | {recall} | {accuracy} |'.format(**r))
    (ROOT/'reports'/f'D6c_{tag}.md').write_text(chr(10).join(lines)+chr(10),encoding='utf8')
    return verdict


def main():
    rows,sig=freeze()
    plan=grid(rows)
    ok,failed=reconcile(plan,sig,JsonlLog(OUT/'runs.jsonl'))
    attempts=audit(ok)
    pilot=len(ok)==180 and all(r['pilot'] for r in ok.values())
    check(not failed and (pilot or len(ok)==1440),'incomplete panel, see audit.csv')
    selected=[x for x in rows if not pilot or x['pilot']]
    stats,recalls=analyze(pairs(selected,ok),5 if pilot else 40)
    cost=costs(ok,selected)
    for name,data in [('contrasts.csv',stats),('costs.csv',cost),('recall.csv',recalls)]:table(name,data)
    verdict=report(stats,recalls,cost,attempts,pilot)
    atomic_write_json(OUT/'summary.json',dict(signature=sig,attempts=dict(attempts),journal=sha(OUT/'runs.jsonl'),verdict=verdict,estimates=stats,cost=cost,recall=recalls))
    print('H16',verdict,len(ok))


if __name__=='__main__':main()
