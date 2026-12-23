import sys,json
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import d6b_adapter as A
from d6b_inputs import C,D,KEYS,CACHE,digest,tokenizer,methods,ROOT,OUT


class Stub:
    def encode_documents(self,texts):return np.ones((len(texts),4),dtype=np.float32)
    def encode_query(self,q):return np.ones(4,dtype=np.float32)


def test_grid():
    assert sum(len(methods(k)) for k in D['lengths_k'])*40*10*2==11200
    assert A.recall([[8,10]],[[7,10],[8,9]])==[False,True]


@pytest.mark.parametrize('key',KEYS)
def test_adapters(key):
    tok=tokenizer(C['readers'][key])
    for tag in ('32-code-CR1','64-code-CR1','32-babilong-qa5','64-babilong-qa5'):
        records=[json.loads(l) for l in (CACHE/(tag+'.jsonl')).read_text(encoding='utf8').splitlines()]
        row=next(r['data'][-1] for r in records if not r['reason'])
        x=json.loads((CACHE/(digest(row['id'])+'.json')).read_bytes())
        obj=A.selector(tok,key,'code' in tag,Stub())
        tail,_,_=A.prepare(x,row,key,'m0',tok,obj)
        if row['k']==32:
            native,_,_=A.prepare(x,row,key,'native',tok,obj)
            assert native==tail
        else:assert len(tail)+row['reserve']==32768
        for arm in ('pt','forced','evidence'):
            ids,stats,index=A.prepare(x,row,key,arm,tok,obj)
            assert len(ids)+row['reserve']<=32768
            if arm!='pt':assert stats['all_hit']
            if index is not None:
                assert ids==A.prepare(x,row,key,arm,tok,obj,index)[0]


def test_failures_and_pairing():
    from d6b_summary import reach, draws
    assert reach([1,.9,.899,.99,1,1],.3)==2
    assert reach([.29,1,1,1,1,1],.30)==0
    assert reach([1,.9,.9,1,1,1],.3)==6
    assert reach([.32,.29,.4,.4,.4,.4],.3)==1
    a=draws(['a','b','c'],['r','r','s'],np.random.default_rng(0),20)
    assert np.all(a[:,2]==2)


def test_journal_scope(tmp_path):
    from d6b_check import reconcile, JsonlLog
    log=JsonlLog(tmp_path/'journal')
    x=dict(id='x',document='doc',task='synth:S1',k=32,pilot=True,source='a',reserve=64,readers={'r':dict(spans=[[0,2]])})
    plan={'r/pt/x':('r',x,'pt')}
    y=dict(id='r/pt/x',example='x',reader='r',arm='pt',task=x['task'],k=32,pilot=True,source='a',document='doc',signature='s',git_dirty=False,status='failed')
    log.append(y)
    assert reconcile(plan,'s',log)[1]==set(plan)
    with pytest.raises(ValueError):reconcile(plan,'wrong',log)
    y.update(status='ok',prompt=100,prefill=100,new=2,score=1,peak=10,ttft_s=1,wall=1,hits=[True])
    log.append(y)
    assert not reconcile(plan,'s',log)[1]
    log.append(y)
    with pytest.raises(ValueError):reconcile(plan,'s',log)


def test_source_exact_endpoint():
    for tag in ('256-code-CR1','256-synth-S2_multivalue'):
        path=CACHE/(tag+'.jsonl')
        rows=next(x['data'] for x in map(json.loads,path.read_text(encoding='utf8').splitlines()) if not x['reason'])
        for r in rows:
            assert min(x['tokens'] for x in r['readers'].values())==262144
            assert r['added_bytes']>=0


def test_e29_tables_use_paired_draws(monkeypatch,tmp_path):
    import d6b_summary as s
    import d6b_check as ck
    import pcm.runlog
    monkeypatch.setattr(s,'OUT',tmp_path)
    monkeypatch.setattr(s,'ROOT',tmp_path)
    (tmp_path/'reports').mkdir()
    original=s.draws
    monkeypatch.setattr(s,'draws',lambda a,b,c:original(a,b,c,n=25))
    def group(k):
        return [dict(task=t,k=k,id=f'{k}/{t}/{i}',document=f'{k}/{t.split(":")[0] if t.startswith("code") else t}/{i}') for t in s.TASKS for i in range(40)]
    base=group(8)
    monkeypatch.setattr(s,'read',lambda p:dict(rows=base))
    monkeypatch.setattr(s,'reference',lambda:[dict(example_id=x['id'],reader=key,score=1,prompt=100,new=1) for key in KEYS for x in base])
    rows=[x for k in s.LENS for x in group(k)]
    ok={}
    for key in KEYS:
        for x in rows:
            for a in methods(x['k']):
                ok[key+'/'+a+'/'+x['id']]=dict(score=float(a!='m0'),prompt=100,new=1,all_hit=True,recall=1.,cold_s=1.,index_s=0.,cut_s=0.,selection_s=0.,ttft_s=.5,prefill_s=.5,decode_s=.1,peak=8.,warm_s=.3,warm={'valid':True})
    results,verdict,comp,curves=s.evaluate(rows,ok)
    assert all(verdict.values()) and len(curves)==300
    s.report(results,verdict,comp,curves)
    s.plot(results)
    assert (tmp_path/'reach.png').stat().st_size>0
    assert (tmp_path/'reports/D6b_transfer.md').exists()


@pytest.mark.parametrize('key',KEYS)
def test_e29_oversized_gold(key):
    row=next(x for x in json.loads((OUT/'manifest.json').read_bytes())['rows'] if x['id']=='babilong-qa3-256k-006')
    row['pages']=json.loads((OUT/'pages.json').read_bytes())[row['id']]['pages']
    x=json.loads((CACHE/(digest(row['id'])+'.json')).read_bytes())
    tok=tokenizer(C['readers'][key])
    obj=A.selector(tok,key,False,Stub())
    ids,v,index=A.prepare(x,row,key,'forced',tok,obj)
    assert v['forced_fallback']=='token_windows' and v['gold_unit_cost']>D['budget']
    assert v['all_hit'] and len(v['hits'])==148 and v['source_tokens']<=D['budget']
    assert len(ids)+row['reserve']<=32768 and ids==A.prepare(x,row,key,'forced',tok,obj,index)[0]
    print(key,v['source_tokens'],v['margin'],len(ids))


def test_d086_d087_d088_prefix(tmp_path,monkeypatch):
    import d6b_check as B
    plan=B.grid(json.loads((OUT/'manifest.json').read_bytes())['rows'])
    sig=json.loads((OUT/'freeze.json').read_bytes())['signature']
    with (OUT/'runs.jsonl').open('rb') as f:
        block=b''.join(f.readline() for _ in range(9501))
    monkeypatch.setattr(B,'OUT',tmp_path)
    (tmp_path/'freeze.json').write_text(json.dumps(dict(signature=sig)))
    p=tmp_path/'runs.jsonl'
    p.write_bytes(block)
    log=B.JsonlLog(p)
    assert len(B.reconcile(plan,sig,log)[0])==9498
    last=json.loads(block.splitlines()[-1])
    log.append(last)
    with pytest.raises(ValueError,match='changed run'):B.reconcile(plan,sig,log)
    p.write_bytes(block)
    log.append(dict(last,signature=sig))
    assert B.reconcile(plan,sig,log)[1]=={last['id']}
    p.write_bytes(b' '+block)
    with pytest.raises(ValueError,match='prefix drift'):B.reconcile(plan,sig,log)


@pytest.mark.parametrize('stop,tokens,n,seen,count,valid',[
    ('eos',[4,9],6,6,2,True), ('limit',[4,5],6,6,2,True),
    ('eos',[4,5],6,6,2,False), ('eos',[9,9],6,6,2,False),
    ('eos',[9],6,6,1,False), ('eos',[4,9],5,5,2,False),
    ('eos',[4,9],6,5,2,False), ('eos',[4,9],6,6,1,False),
    ('word',[4,9],6,6,2,False), ('limit',[4],6,6,1,False)])
def test_d087_boundary(monkeypatch,stop,tokens,n,seen,count,valid):
    import io
    from types import SimpleNamespace
    final=dict(tokens=tokens,stop=True,stop_type=stop,truncated=True,
               tokens_evaluated=seen,tokens_predicted=count,
               timings=dict(prompt_n=n,prompt_ms=1,predicted_ms=1))
    monkeypatch.setattr(A.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'data: '+json.dumps(final).encode()))
    s=SimpleNamespace(url=lambda p:'http://localhost'+p,request_timeout=1)
    tok=SimpleNamespace(decode=lambda ids,**kw:str(ids))
    def run():return A.completion(s,tok,dict(native=8,stops=[9]),[1]*n,2)
    if valid:
        result=run()
        assert result['boundary'] and result['stop']==stop
        if stop=='eos':assert result['prediction']=='[4]'
    else:
        with pytest.raises(ValueError):run()


@pytest.mark.parametrize('reuse,changed,discard',[
    (True,{},True),(False,{},False),(True,{'truncated':True},False),
    (True,{'tokens_evaluated':5},False),(True,{'tokens_predicted':5},False),
    (True,{'tokens':[2,4]},False),(True,{'stop_type':'limit'},False),
    (True,{'tokens':[9,9]},False),(True,{'cache_n':4},False),
    (True,{'predicted_n':2},False)])
def test_d088_short_stream(monkeypatch,reuse,changed,discard):
    import io
    from types import SimpleNamespace
    timing=dict(predicted_n=3,prompt_n=1 if reuse else 6,cache_n=5 if reuse else 0)
    event=dict(tokens=[4,9],stop=True,stop_type='eos',truncated=False,
               tokens_evaluated=6,tokens_predicted=3,timings=timing)
    for key,value in changed.items():
        (timing if key in timing else event)[key]=value
    monkeypatch.setattr(A.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'data: '+json.dumps(event).encode()))
    server=SimpleNamespace(url=lambda p:'http://localhost'+p,request_timeout=1)
    with pytest.raises(ValueError) as err:
        A.completion(server,None,dict(native=16,stops=[9]),[1]*6,4,reuse)
    assert isinstance(err.value,A.ShortWarmStream)==discard
    if discard:
        rec=err.value.args[0]
        assert not rec['valid'] and rec['received']==2 and rec['predicted']==3
        assert 'prediction' not in rec and 'output_hash' not in rec
