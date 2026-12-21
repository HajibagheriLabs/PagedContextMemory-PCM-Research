"""E28 answer-independent candidate list and per-tokenizer offsets."""
import json
from collections import Counter
from functools import lru_cache

import make_code_data as mc
from pcm.eval import runner as R
from pcm.tasks import synth
from pcm.tasks.common import get_tokenizer, load_task_config, repo_path
from pcm.tasks.code import questions as Q
from pcm.tasks.code.build import Repo, cache_dir_for
from pcm.readers.readiness import C, HOME, ROOT, check, digest, render, tokenizer
from pcm.runlog import atomic_write_json

CACHE = ROOT/'data/cache/e28'


def prompt(x, arm):
    system, left, right = R.prompt_for(x)
    body = x['context']
    if arm == 'empty':
        body = ''
    if arm == 'oracle':
        spans = sorted({(e['char_start'],e['char_end']) for e in x['evidence']})
        body = '\n[...]\n'.join(body[a:b] for a,b in spans)
    return (system+'\n\n' if system else '') + left + body + right


def offsets(tok, x):
    text = x['context']
    enc = tok(text,return_offsets_mapping=True,add_special_tokens=False)
    bounds = enc['offset_mapping']
    spans = []
    for e in x['evidence']:
        a,b = e['char_start'],e['char_end']
        check(0<=a<b<=len(text) and text[a:b]==e.get('text',text[a:b]), 'source mismatch')
        hits = [j for j,(lo,hi) in enumerate(bounds) if lo<b and hi>a and hi>lo]
        start,end = hits[0],hits[-1]+1
        check(text[a:b] in tok.decode(enc['input_ids'][start:end],clean_up_tokenization_spaces=False), 'offset mismatch')
        spans.append([start,end])
    return dict(tokens=len(bounds),spans=spans)


def candidates():
    tc,cc = load_task_config(),mc.load_config()
    tok = get_tokenizer(tc['tokenizer'])
    pool = synth.BookPool(synth.ensure_book_cache(tok,tc))
    for task in C['tasks'][:3]:
        for i in range(C['n']*3):
            yield task,lambda i=i,task=task:[synth.generate_example(task.split(':')[1],8192,C['seed'],i,tok,pool,length_name='8k',cfg=tc)]
    for task in C['tasks'][3:8]:
        for x in R.load_examples(task,'8k',C['n'],0,tc):
            yield task,lambda x=x:[x]
    repos = [(k,v) for k,v in mc.pinned(cc).items() if v['split']=='test']

    @lru_cache(maxsize=12)
    def repo(j):
        name,e = repos[j]
        return Repo(repo_path(cc['repos']['dir'])/e['archive'],tok,cc['documents']['header'],cache_dir_for(cc),
                    name=name,commit=e['commit'])

    def code(i):
        doc = Q.generate_document(repo(i%len(repos)),'test','8k',C['seed'],i,tok,cc)
        return [Q.reword(Q.examples_of(doc,t.split('@')[0],cc),t,cc) for t in ['CR1','CR2@a2']]
    for i in range(C['n']*3):
        yield 'code:CR1',lambda i=i:code(i)


def build():
    CACHE.mkdir(exist_ok=True,parents=True)
    HOME.mkdir(exist_ok=True,parents=True)
    toks = {k:tokenizer(r) for k,r in C['readers'].items()}
    from pathlib import Path
    import yaml
    budgets = yaml.safe_load((ROOT/'configs/pcm_text_8b.yaml').read_text())['max_new_tokens']
    seen,depth = Counter(),Counter()
    rows,excluded = [],[]
    idx = Counter()
    for task,make in candidates():
        j=idx[task]
        idx[task]+=1
        if seen[task]>=C['n'] or (not task.startswith('babilong') and depth[task,j%10]>=C['n']//10):
            continue
        try:
            xs=make()
        except Q.GenerationError as e:
            excluded.append([task,j,str(e)])
            continue
        x=xs[0]
        source=x['context']
        counts = {k:len(t.encode(source,add_special_tokens=False)) for k,t in toks.items()}
        if not task.startswith('babilong') and not 8192*.95<=min(counts[k] for k in C['E29']['readers'])<=8192:
            excluded.append([task,j,counts])
            continue
        for x in xs:
            t=task if len(xs)==1 else 'code:'+x['task']
            x['max_new_tokens']=budgets.get(t,x['max_new_tokens'])
            info={}
            for k,tok in toks.items():
                m=offsets(tok,x)
                m['prompts']={}
                for arm in C['controls']:
                    _,ids=render(tok,C['readers'][k],prompt(x,arm))
                    check(len(ids)+x['max_new_tokens']<=C['readers'][k]['native'],'8K overflow')
                    m['prompts'][arm]=[len(ids),digest(str(ids))]
                info[k]=m
            row=dict(task=t,id=x['id'],document=x.get('doc_id',x['id']),index=x['index'],split='test',
                     prior=t.startswith('babilong'),source=digest(source),bytes=len(source.encode()),seed=x.get('seed'),
                     repo=x.get('repo'),params=x.get('params'),depth=x.get('depth_decile'),question=x['question'],
                     evidence=[[e['char_start'],e['char_end']] for e in x['evidence']],gold=x['answers'],
                     reserve=x['max_new_tokens'],readers=info)
            atomic_write_json(CACHE/(digest(x['id'])+'.json'),x)
            rows.append(row)
            seen[t]+=1
            depth[t,j%10]+=1
            if seen[t]%10==0:print(t,seen[t],flush=True)
    doc=dict(rows=rows,excluded=excluded,counts=dict(seen),generator='6c853cd',
             selector=digest(json.dumps(C['selector'],sort_keys=True)))
    check(len({x['id'] for x in rows})==len(rows),'duplicate ID')
    if not all(seen[t]==C['n'] for t in C['tasks']):
        atomic_write_json(CACHE/'candidates.json',doc)
    check(all(seen[t]==C['n'] for t in C['tasks']),str(seen))
    path=HOME/'manifest.json'
    if path.exists():
        check(json.loads(path.read_text(encoding='utf8'))==doc,'manifest drift')
    else:
        atomic_write_json(path,doc)


if __name__=='__main__':
    build()
