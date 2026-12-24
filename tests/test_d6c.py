"""D6c regression fixtures. No real questions or GPU requests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pytest
import d6c_summary as s
import d6c_adapter as a
import run_d6c as run


def test_manifest_settings():
    assert s.D['answers']=={t:s.BUDGET[t] for t in s.TASKS}
    assert s.D['cap_gpu_hours']==24 and s.LENS==[64,128]
    assert s.C['readers'][s.KEYS[0]]['native']==131072
    assert s.D['controls']==['native','pt']


def test_overflow_before_submission():
    with pytest.raises(ValueError,match='answer room'):
        a.completion(None,None,{'native':131072},[0]*131072,1)


def test_audit(tmp_path):
    j=s.JsonlLog(tmp_path/'test.jsonl')
    x=dict(id='a',task='dummy',source='s',document='d',k=64,pilot=True,reserve=20)
    plan={'pt/a':('g',x,'pt')}
    r=dict(x,id='pt/a',example='a',arm='pt',reader='g',signature='f')
    j.append(dict(r,status='failed'))
    assert s.reconcile(plan,'f',j)[1]=={'pt/a'}
    j.append(dict(r,status='ok',score=1,prompt=3,prefill=3,cache_hit=0,new=2,ttft_s=1,cold_s=2,peak=4,hits=[True],warm={'valid':False}))
    assert not s.reconcile(plan,'f',j)[1]
    with pytest.raises(ValueError):s.reconcile(plan,'z',j)
    j.append(dict(r,status='failed'))
    with pytest.raises(ValueError):s.reconcile(plan,'f',j)


def test_paired_report(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'OUT',tmp_path)
    monkeypatch.setattr(s,'ROOT',tmp_path)
    (tmp_path/'reports').mkdir()
    by={}
    for k in s.LENS:
        for t in s.TASKS:
            g=[]
            for i in range(5):
                doc=('code' if t.startswith('code') else t)+str(i)
                x=dict(source=doc,repo=None)
                base=dict(score=0,prompt=60000,cold_s=10,index_s=0,warm_s=1,warm=dict(valid=True))
                g.append((x,base,dict(base,score=1,prompt=16000,cold_s=4,recall=1,all_hit=True)))
            by[k,t]=g
    data,r=s.analyze(by,5)
    assert all(v['lo']==1 for v in data if v['metric']=='score')
    assert s.report(data,r,[],{},True)=='Pending full coverage'
    assert len(list(tmp_path.glob('*.png')))==4
    assert s.report(data,r,[],{},False)=='Supported'
    for v in data:v['lo']=0
    assert s.report(data,r,[],{},False)=='Unsupported'


def test_clock(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'OUT',tmp_path)
    monkeypatch.setattr(run.time,'monotonic',lambda:100.)
    c=run.Clock()
    c.save(600)
    resumed=run.Clock()
    assert resumed.old==600
    with pytest.raises(ValueError):resumed.save(24*3600-600)
    with pytest.raises(ValueError):c.save(-1)
    with pytest.raises(ValueError):c.save(24*3600)
