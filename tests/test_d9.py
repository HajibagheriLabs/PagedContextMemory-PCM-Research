import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_d9 as d


def test_grid():
    cells = list(d.grid())
    assert len(set(cells))==len(cells)==106
    assert sum(x[-1] for x in cells)==19500
    assert sum(x[0]=='m1' for x in cells)==10
    assert all(t!='synth:S1' and l=='128k' and n==30 for k,s,l,t,n in cells if k=='m1')
    assert all(d.needed(l,t,False)>=5 and d.needed(l,t,True)>=n for k,s,l,t,n in cells)
    assert len({d.source_path(t,l,s,0) for k,s,l,t,n in cells if t.startswith('synth')})==12


def test_dense_rounding():
    m=d.d5.method(d.B,131073,d.D['kv'],True)
    assert m['window']==131328 and m['backend']['yarn_factor']==4.1
    assert m['backend']['cache_prompt']


def test_resume_and_projection(tmp_path):
    c=dict(hash='xyz',task='code:CR3',length='128k',seed=1,kind='pt',n=100,m=dict(window=32768),rows=[dict(id=str(i)) for i in range(5)])
    journal=d.JsonlLog(tmp_path/'runs.jsonl')
    for uid in d.ids(c,True):
        row=dict(id=uid,status='ok',git_dirty=False,method_hash='xyz',task=c['task'],length=c['length'],seed=1,
                 score=0,prompt_tokens=16384,pilot=True,timings=dict(total_s=4,prepare_s=1))
        journal.append(row)
    saved=d.audit([c],True,journal)
    assert d.project([c],saved)['hours']==pytest.approx(95*4/3600)
    journal.append(row)
    with pytest.raises(ValueError):
        d.audit([c],True,journal)


def test_d4_identity():
    assert d.method('pa','synth:S1',{})['name']=='pa-p512-t-4-m16384-8b-q8-c32k'
    assert d.method('pt','code:CR2@a2',{})['name']=='pt-code-p512-b16384-8b-q8-c32k'
    assert d.method('oracle','code:CR3',{})['name']=='m3t-code-8b-q8-c32k'
    assert d.method('m0','synth:S1',{})['name']=='m0-8b-q8-c32k'


def test_pilot_speed_contract():
    for kind in ('m1','pt'):
        m=d.method(kind,'code:CR1',{'code':131072})
        n=130000 if kind=='m1' else 16000
        c=dict(kind=kind,m=m,hash='test',length='128k',task='code:CR1',
               rows=[dict(id=str(i),tokens=n) for i in range(5)])
        rows={key:dict(status='ok',git_dirty=False,prompt_tokens=n,
                       timings=dict(prompt_tok_per_s=1e6)) for key in d.ids(c,True)}
        speed=d.validate_speed([c],rows)
        assert speed['reference']>0
        if kind=='m1':
            assert speed['kv']==d.D['kv']


def test_integrated_intervals():
    import d9_summary as summary
    assert summary.interval([1,1,1])==[1,1,1]
    assert summary.interval([-1,0,1])==[0,-1,1]
    grid={'a':{'pt':{'1M':dict(accuracy=.5,prompt_tokens=900)}},'b':{}}
    assert summary.curve(grid,['a','b'],'pt')=={}
    assert summary.curve(grid,['a'],'pt')=={'1M':[.5,900.]}
