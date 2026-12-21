"""Deterministic text-only E29 panel construction. No reader or answer scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json, time, random, unicodedata, yaml, os
from collections import Counter
from functools import lru_cache
from pcm.readers.readiness import C,HOME,ROOT,check,digest,render,tokenizer,sha
from pcm.runlog import atomic_write_json, JsonlLog
from d6a_inputs import load_task_config, mc, Q, get_tokenizer, synth, Repo, repo_path, cache_dir_for, R, prompt

F=ROOT/'configs/d6b_transfer.yaml'
D=yaml.safe_load(F.read_bytes())
OUT=ROOT/'results'/D['experiment']
CACHE=ROOT/'data/cache/e29'
KEYS=D['readers']
TASKS=C['tasks']
LENS=D['lengths_k']


def methods(k):
    return (['native'] if k<=32 else [])+['pt','m0']+(['forced','evidence'] if k==256 else [])


def encode(t,s):
    return t.backend_tokenizer.encode(s,add_special_tokens=False)


def extend(source,counts,toks,book,code):
    # End the original document at a paragraph boundary. Search only the new suffix.
    n=262144
    if min(counts.values())>=n:
        return source
    text=book if not code else '# '+book.replace('\n','\n# ')
    head=source+'\n\n'
    cut=head.rfind('\n',0,len(head)-40)
    if cut<0: cut=0
    tail=head[cut:]
    base={k:counts[k]-len(encode(t,source[cut:])) for k,t in toks.items()}
    offsets={k:encode(t,tail+text).offsets for k,t in toks.items()}
    if any(n-base[k]>=len(v) for k,v in offsets.items()):
        return None
    end=max(v[n-base[k]-1][1] for k,v in offsets.items())
    for step in [0]+[v for i in range(1,18) for v in (i,-i)]:
        suffix=(tail+text)[:end+step]
        if min(base[k]+len(encode(t,suffix)) for k,t in toks.items())==n:
            return head[:cut]+suffix
    return None


@lru_cache(None)
def resources():
    tc,cc=load_task_config(),mc.load_config()
    tok=get_tokenizer(tc['tokenizer'])
    tc['synth']['prompt_reserve']=640
    tc['synth']['length_tolerance']=.05
    cc['documents']['lengths']['32k']=31600
    pool=synth.BookPool(synth.ensure_book_cache(tok,tc))
    toks={k:tokenizer(C['readers'][k]) for k in KEYS}
    repos=[(name,v) for name,v in mc.pinned(cc).items() if v['split']=='test']
    @lru_cache(maxsize=12)
    def repo(j):
        name,e=repos[j%len(repos)]
        return Repo(repo_path(cc['repos']['dir'])/e['archive'],tok,cc['documents']['header'],cache_dir_for(cc),name=name,commit=e['commit'])
    return tc,cc,tok,pool,toks,lambda i:repo(i%len(repos))


def candidates(task,k):
    tc,cc,tok,pool,toks,repo=resources()
    name=f'{k}k'
    if task.startswith('babilong'):
        for stop in (40,60,80,100):
            start=0 if stop==40 else stop-20
            for x in R.load_examples(task,name,stop,0,tc)[start:]:
                yield x['index'],lambda x=x:[x]
        return
    def make(i):
        if task.startswith('synth'):
            x=synth.generate_example(task.split(':')[1],k*1024,3,i,tok,pool,length_name=name,cfg=tc)
            x['benchmark']='synth'
            return [x]
        doc=Q.generate_document(repo(i),'test',name,3,i,tok,cc)
        return [Q.reword(Q.examples_of(doc,t.split('@')[0],cc),t,cc) for t in ('CR1','CR2@a2')]
    for i in range(D['candidate_limit']):
        yield i,lambda i=i:make(i)


@lru_cache(None)
def symbols():
    return {s for k,t in resources()[4].items() for s in t.convert_ids_to_tokens(C['readers'][k]['controls']+C['readers'][k]['stops'])}


def collision(s):
    return any(v in s for v in symbols())


def prepare(xs,task,k,i):
    tc,cc,tok,pool,toks,repo=resources()
    x=xs[0]
    s=x['context']
    orig=len(s.encode())
    generated=not task.startswith('babilong')
    enc={a:encode(t,s) for a,t in toks.items()}
    counts={a:len(v) for a,v in enc.items()}
    if generated and k==256:
        book=synth.build_haystack(pool,pool.order('test',3),i+37,.4,20000,'\n\n').text
        s=extend(s,counts,toks,book,len(xs)>1)
        if s is None:return 'extension',counts
        enc={a:encode(t,s) for a,t in toks.items()}
        counts={a:len(v) for a,v in enc.items()}
    n=k*1024
    if generated and not (n if k==256 else .95*n)<=min(counts.values())<=n:
        return 'length',counts
    if collision(s):return 'control token',counts
    if not unicodedata.is_normalized('NFC',s):return 'non-NFC',counts
    rows=[]
    for x in xs:
        t=task if len(xs)==1 else 'code:'+x['task']
        x['context']=s
        x['length_tokens']=counts[KEYS[1]]
        x['length_nominal']=n
        x['max_new_tokens']=BUDGET[t]
        if not x['evidence']:return 'missing evidence',counts
        meta={}
        for key,tok0 in toks.items():
            spans=[]
            for e in x['evidence']:
                a,b=e['char_start'],e['char_end']
                lo=enc[key].char_to_token(a)
                hi=enc[key].char_to_token(b-1)
                if lo is None or hi is None or s[a:b] not in tok0.decode(enc[key].ids[lo:hi+1],clean_up_tokenization_spaces=False):
                    return 'offset',counts
                spans.append([lo,hi+1])
            if generated and key==KEYS[1]:
                pos=next((j for j,e in enumerate(x['evidence']) if e.get('designated')),0)
                if spans[pos][0]*10//counts[key]!=i%10:return 'depth',counts
            size=None
            if k<=32:
                text,ids=render(tok0,C['readers'][key],prompt(x,'native'))
                size=len(ids)+x['max_new_tokens']
                if size>=32768:return 'native capacity',dict(counts,formatted=size)
            meta[key]=dict(tokens=counts[key],spans=spans,formatted_reserve=size)
        path=CACHE/(digest(x['id'])+'.json')
        atomic_write_json(path,x)
        rows.append(dict(id=x['id'],task=t,k=k,index=i,document=x.get('doc_id',x['id']),seed=x.get('seed'),split='test',repo=x.get('repo'),depth=x.get('depth_decile'),source=digest(s),file=sha(path),added_bytes=len(s.encode())-orig,reserve=x['max_new_tokens'],readers=meta))
    return None,rows


BUDGET={r['task']:r['reserve'] for r in json.loads((HOME/'manifest.json').read_bytes())['rows']}


def cell(job):
    k,task,limit=job
    start=time.monotonic()
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/(str(k)+'-'+task.replace(':','-')+'.jsonl')
    log=JsonlLog(path)
    prev={r['index']:r for r in log.rows()}
    check(not log.bad_lines,'corrupt candidates')
    sig=sha(Path(__file__))+sha(F)
    counts=Counter()
    rows=[]
    exclusions=[]
    for i,make in candidates(task,k):
        if sum(counts.values())>=limit:break
        if not task.startswith('babilong') and counts[i%10]>=4:continue
        if i in prev:
            record=prev[i]
            original='c8700c0aef335207f5c210cc9076621dd4c574179736bb23de63839613f8084e390bc9ebccbb54e66a8170ea82a747af8aa6d32e30a44d92bc5b438570ab3f73'
            check(record['sig'] in (sig,original),'candidate revision changed')
            if record['sig']==original and not record['reason']:
                row=record['data'][0]
                p=CACHE/(digest(row['id'])+'.json')
                check(sha(p)==row['file'],'source drift')
                if collision(json.loads(p.read_bytes())['context']):
                    record=dict(record,reason='control token',data=row['source'])
        else:
            try:
                reason,data=prepare(make(),task,k,i)
            except (Q.GenerationError,synth.GenerationError) as exc:
                reason,data='generator',str(exc)[:350]
            record=dict(index=i,reason=reason,data=data,sig=sig)
            if limit==40:log.append(record)
        if record['reason']:
            exclusions.append({a:b for a,b in record.items() if a!='sig'})
            if limit<40 and len(exclusions)>=5:break
        else:
            counts[i%10]+=1
            rows.extend(record['data'])
            if sum(counts.values())>=limit:break
        if limit==40 and i%25==0:print(k,task,i,len(rows),flush=True)
    print('done',k,task,len(rows),Counter(x['reason'] for x in exclusions),round(time.monotonic()-start,2),flush=True)
    return dict(k=k,task=task,rows=rows,excluded=exclusions)
