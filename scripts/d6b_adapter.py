"""E29 adapters. Retrieval uses the D4 implementations with reader-specific offsets."""
import time, json, urllib.request, unicodedata
import psutil, torch, yaml
from d6b_inputs import ROOT, C, D, R, prompt, render, digest, check
from pcm.chunking import cut_document
from pcm.index.code_units import cut_code
from pcm.index.ingest import ingest_document


class Cold:
    """Measure a new document every time. Store nothing across questions."""
    def load(self,*args):return None
    def save(self,*args):pass


def selector(tok,key,code,embedder):
    cfg=yaml.safe_load((ROOT/'configs/pcm_text_8b.yaml').read_bytes())
    cfg.update(reader=key,selection_only=True,build_code_graph=False,graph=None)
    check(all(cfg[k]==D[k] for k in ('budget','page','unit','snap','ranker')),'D4 selector drift')
    obj=object.__new__(R.PCMCode if code else R.PCMText)
    obj.config=cfg
    obj.tokenizer=obj.prep_tokenizer=tok
    obj.model=None
    obj.check_config()
    obj.setup_ranker()
    obj.setup_units()
    obj.page=cfg['page']
    obj.per_page=obj.page//obj.unit
    obj.cache=Cold()
    obj.embedder=embedder
    return obj


def wrapper(tok,r,x):
    system,left,right=R.prompt_for(x)
    marker='__E29_DOCUMENT_BOUNDARY__'
    text,_=render(tok,r,(system+'\n\n' if system else '')+left+marker+right)
    pre,post=text.split(marker)
    return [tok.encode(s,add_special_tokens=False) for s in (pre,post)]


def recall(spans,evidence):
    return [any(l<=a and b<=h for l,h in spans) for a,b in evidence]


def prepare(x,row,key,arm,tok,obj,warm=None):
    t=time.perf_counter()
    r=C['readers'][key]
    meta=row['readers'][key]
    n=meta['tokens']
    gold=meta['spans']
    stats=dict(index_s=0.,selection_s=0.,cut_s=0.)
    idx=None
    if arm in ('native','evidence') or (arm=='m0' and row['k']<=32):
        text,ids=render(tok,r,prompt(x,'oracle' if arm=='evidence' else 'native'))
        if arm!='evidence':check(len(ids)+row['reserve']==meta['formatted_reserve'],'native drift')
        spans=gold if arm=='evidence' else [[0,n]]
    else:
        pre,post=wrapper(tok,r,x)
        if arm=='m0':
            body=tok.encode(x['context'],add_special_tokens=False)
            check(len(body)==n,'tail length')
            room=r['native']-len(pre)-len(post)-row['reserve']
            check(0<room<n,'unexpected tail room')
            spans=[[n-room,n]]
            ids=pre+body[-room:]+post
        else:
            check(arm in ('pt','forced'),'method')
            obj.config['selection']='pages' if arm=='pt' else 'forced_recall'
            ex=dict(x,length_tokens=n,evidence=[dict(e,tok_start=a,tok_end=b) for e,(a,b) in zip(x['evidence'],gold)])
            if warm is None:
                tt=time.perf_counter()
                units=(cut_code if obj.code else cut_document)(tok,x['context'],obj.unit,obj.snap)
                check(units.n_tokens==n,'unit length')
                if 'pages' in row:
                    from d6b_pages import fingerprint
                    check(fingerprint(units)==row['pages'][key],'page drift')
                stats['cut_s']=time.perf_counter()-tt
                tt=time.perf_counter()
                emb,_=ingest_document(units,x['context'],obj.embedder,obj.cache)
                stats['index_s']=time.perf_counter()-tt
            else:units,emb=warm
            idx=units,emb
            tt=time.perf_counter()
            p=dict(example=ex,units=units,**obj.prepare_more(ex,units))
            p['emb']=emb
            sel=obj.select(p)
            spans=[[int(l),int(h)] for l,h in sel['spans']]
            overflow=sel['extra'].get('over_budget',False)
            if arm=='forced' and overflow:
                from pcm.index.select import token_windows
                cost=int(sel['extra']['kept_cost'])
                check(not obj.code and cost>D['budget'] and sel['extra']['neighbours_dropped'],'unexpected forced overflow')
                spans,margin=token_windows(ex['evidence'],n,D['budget'])
                stats.update(forced_fallback='token_windows',margin=margin,gold_unit_cost=cost)
            body,gaps=obj.expand(p,spans,sel['kept'])
            stats.update(selection_s=time.perf_counter()-tt,selected=len(body),pages=int(len(sel['kept_pages'])),gaps=int(gaps))
            ids=pre+body.tolist()+post
            if arm=='forced':
                cost=sum(h-l for l,h in spans) if not obj.code else sel['extra']['kept_cost']
                check(all(recall(spans,gold)) and cost<=D['budget'],'forced recall invalid')
                if overflow:stats.update(pages=0,source_tokens=cost)
    check([v for v in ids if v in r['controls']]==r['controls'],'control tokens')
    check(len(ids)+row['reserve']<=r['native'],'overflow')
    hits=recall(spans,gold)
    stats.update(preparation_s=time.perf_counter()-t,spans=spans,hits=hits,recall=sum(hits)/len(hits),all_hit=all(hits))
    return ids,stats,idx


class ShortWarmStream(ValueError):
    """An unscored repeat ended normally but lacked some generated IDs."""


def completion(s,tok,r,ids,limit,reuse=False):
    check(len(ids)+limit<=r['native'],'answer room')
    data=dict(prompt=ids,temperature=0,top_k=1,seed=0,cache_prompt=reuse,return_tokens=True,
              n_predict=limit,stream=True,n_probs=0,response_fields=['tokens','stop','tokens_evaluated','tokens_predicted','timings','truncated','stop_type'])
    start=time.perf_counter()
    req=urllib.request.Request(s.url('/completion'),data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    generated=[]
    first=None
    final=None
    with urllib.request.urlopen(req,timeout=s.request_timeout) as resp:
        for line in resp:
            if not line.startswith(b'data:'):continue
            payload=line[5:].strip()
            if payload==b'[DONE]':break
            a=json.loads(payload)
            if 'error' in a:raise RuntimeError(str(a['error'])[:500])
            if a.get('tokens') and first is None:first=time.perf_counter()-start
            generated.extend(a.get('tokens',[]))
            if a.get('stop'):
                final=a
                break
    dt=time.perf_counter()-start
    check(final is not None and first is not None,'incomplete event stream')
    m=final['timings']
    check(final['tokens_evaluated']==len(ids) and (reuse or m['prompt_n']==len(ids)),'input loss or cold cache hit')
    predicted=final['tokens_predicted']
    # D-088. Only the diagnostic repeat can be discarded. Never score partial IDs.
    if (reuse and 0<len(generated)<predicted<=limit and m.get('predicted_n')==predicted
            and 0<m['prompt_n']<len(ids) and m.get('cache_n')==len(ids)-m['prompt_n']
            and final['truncated'] is False and final['stop_type']=='eos'
            and generated[-1] in r['stops'] and not any(v in r['stops'] for v in generated[:-1])):
        raise ShortWarmStream(dict(valid=False,reason='short_token_stream',prompt=len(ids),
                                   prefill=m['prompt_n'],cache_hit=m['cache_n'],predicted=predicted,
                                   received=len(generated),stop='eos',last_id=generated[-1],seconds=dt))
    check(predicted==len(generated)<=limit,
          f'token stream count predicted={predicted} received={len(generated)} limit={limit} reuse={reuse}')
    boundary=bool(final['truncated'])
    if boundary:
        # b11681 checks capacity before it reports a final EOS (D-087).
        at_end=len(ids)+len(generated)==r['native'] and len(generated)==limit
        eos=(final['stop_type']=='eos' and generated[-1] in r['stops']
             and not any(v in r['stops'] for v in generated[:-1]))
        check(at_end and (final['stop_type']=='limit' or eos),
              f"unexpected truncation prompt={len(ids)} generated={len(generated)}/{limit} "
              f"stop={final['stop_type']} last={generated[-1]} reuse={reuse}")
    end=next((i for i,v in enumerate(generated) if v in r['stops']),len(generated))
    return dict(prediction=tok.decode(generated[:end],skip_special_tokens=True).strip(),new=len(generated),stop=final['stop_type'],
                boundary=boundary,prompt=len(ids),prefill=m['prompt_n'],cache_hit=len(ids)-m['prompt_n'],ttft_s=first,
                prefill_s=m['prompt_ms']/1000,decode_s=m['predicted_ms']/1000,seconds=dt,output_hash=digest(str(generated)))
