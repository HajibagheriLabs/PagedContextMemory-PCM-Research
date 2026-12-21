"""Paired E28 controls with no changes to the original benchmark scorers."""
import json
import random
import statistics
import time
from pcm.eval import metrics
from pcm.readers.readiness import C, HOME, check, answer, digest, render, sha
from pcm.runlog import atomic_write_json
from d6a_inputs import CACHE, prompt


def schedule(rows):
    arms=C['controls']
    rng=random.Random(C['order_seed'])
    orders={}
    cycle=[0,1,2]
    for row in rows:
        doc=row['document']
        if doc not in orders:
            if len(orders)%3==0:
                rng.shuffle(cycle)
            i=cycle[len(orders)%3]
            orders[doc]=arms[i:]+arms[:i]
        for arm in orders[doc]:
            yield row,arm


def evaluate(key,r,s,tok,save,prior,stage):
    manifest=HOME/'manifest.json'
    panel=sha(manifest)
    rows=json.loads(manifest.read_text(encoding='utf8'))['rows']
    check(len(rows)==C['n']*len(C['tasks']) and len({x['id'] for x in rows})==len(rows),'IDs')
    check(all(len([x for x in rows if x['task']==t])==C['n'] for t in C['tasks']),'strata')
    _,ids=render(tok,r,'Name one season of the year.')
    warm=answer(s,tok,r,ids,C['fixture_reserve'])
    done=dict(prior)
    for pilot in (True,False):
        counts={t:0 for t in C['tasks']}
        costs={}
        for row,arm in schedule(rows):
            task=row['task']
            j=counts[task]//len(C['controls'])
            counts[task]+=1
            if (j<C['pilot'])!=pilot:
                continue
            uid='/'.join([key,arm,row['id']])
            if uid not in done:
                start=time.perf_counter()
                ex=json.loads((CACHE/(digest(row['id'])+'.json')).read_text(encoding='utf8'))
                check(digest(ex['context'])==row['source'] and ex['answers']==row['gold'] and ex['id']==row['id'],'example drift')
                text,ids=render(tok,r,prompt(ex,arm))
                check([len(ids),digest(str(ids))]==row['readers'][key]['prompts'][arm],'prompt drift')
                if r['arch']=='qwen3':
                    import unicodedata
                    check(unicodedata.is_normalized('NFC',text),'non-NFC scored input')
                y=answer(s,tok,r,ids,row['reserve'])
                y.update(id=uid,reader=key,example_id=row['id'],document=row['document'],task=task,
                         pilot=pilot,arm=arm,status='ok',panel=panel,wall=time.perf_counter()-start,
                         score=metrics.score(y['prediction'],ex))
                save(y)
                done[uid]=y
            check(done[uid]['panel']==panel,'changed manifest')
            costs.setdefault(task+'/'+arm,[]).append(done[uid])
        if pilot:
            estimates={k:dict(wall=statistics.mean(y['wall'] for y in ys),
                              prefill=statistics.mean(y['timings']['prompt_ms']/1000 for y in ys),
                              decode=statistics.mean(y['timings']['predicted_ms']/1000 for y in ys),
                              peak=max(y['memory']['peak_device_used_gib'] or 0 for y in ys),
                              throughput=statistics.median(y['timings']['prompt_per_second'] for y in ys))
                       for k,ys in costs.items()}
            hours=sum(v['wall'] for v in estimates.values())*(C['n']-C['pilot'])/3600
            atomic_write_json(HOME/(key+'-pilot.json'),dict(cells=estimates,remaining_hours=hours,
                              loading_s=s.ready_s,warmup_s=warm['seconds'],index_s=0,prefix_reuse=False))
            print(key,'remaining row hours',round(hours,3),'peak GiB',max(v['peak'] for v in estimates.values()))
            if stage=='pilot':
                return
