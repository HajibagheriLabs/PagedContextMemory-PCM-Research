import sys
from pathlib import Path

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pcm.readers.readiness import C,tokenizer,render,inventory,HOME,answer
from d6a_probe import fixture
from run_d6a import read


@pytest.mark.parametrize('key',C['readers'])
def test_identity_and_capacity(key):
    r=C['readers'][key]
    old=read(HOME/(key+'.json'))
    assert old==inventory(r,old)
    t=tokenizer(r)
    for text in ['λ 漢字 🌐','def f(x):\n    return x+1']:
        _,ids=render(t,r,text)
        assert text in t.decode(ids,clean_up_tokenization_spaces=False)
    s,ids=fixture(t,r,8192)
    assert len(ids)+C['fixture_reserve']==8192
    with pytest.raises(ValueError,match='overflow'):
        answer(None,t,r,[0]*r['native'],1)


def test_resume_rejects_unpaired_or_changed_rows():
    from d6a_controls import validate_saved
    key=next(iter(C['readers']))
    task=C['tasks'][0]
    prompts={a:[9,'hash'] for a in C['controls']}
    row=dict(id='x',document='d',task=task,readers={key:dict(prompts=prompts)})
    saved=[dict(id=key+'/'+a+'/x',example_id='x',document='d',reader=key,arm=a,
                status='ok',task=task,pilot=True,panel='p',config='c',git_dirty=False,
                prompt=9,prompt_hash='hash',timings=dict(prompt_n=9)) for a in prompts]
    def verify(records):
        return validate_saved(records,[row],key,'p','c',True)
    assert len(verify(saved))==3
    for bad in (saved[:-1],saved+saved,[dict(saved[0],prompt_hash='drift'),*saved[1:]],
                [dict(saved[0],config='drift'),*saved[1:]]):
        with pytest.raises(ValueError):
            verify(bad)


def test_frozen_inputs():
    from collections import Counter
    rows=read(HOME/'manifest.json')['rows']
    assert len({x['id'] for x in rows})==len(rows)==400
    assert len({x['document'] for x in rows})==360
    for task in C['tasks']:
        part=[x for x in rows if x['task']==task]
        assert len(part)==C['n']
        if not task.startswith('babilong:'):
            assert Counter(x['depth'] for x in part)=={i:4 for i in range(10)}
            for x in part:
                assert .95*8192<=min(x['readers'][k]['tokens'] for k in C['E29']['readers'])<=8192
        for x in part:
            for k,r in C['readers'].items():
                meta=x['readers'][k]
                assert len(meta['spans'])==len(x['evidence'])
                assert all(0<=a<b<=meta['tokens'] for a,b in meta['spans'])
                assert all(meta['prompts'][arm][0]+x['reserve']<=r['native'] for arm in C['controls'])


def test_reject_precision_change(tmp_path):
    from types import SimpleNamespace
    from pcm.readers.readiness import layout
    r=C['readers']['glm4_9b_0414_q6kv8']
    log=tmp_path/'bad.log'
    log.write_text('offloaded 41/41 layers to GPU\nn_ctx_seq = 32768\nK (q8_0) V (f16)')
    with pytest.raises(ValueError,match='KV layout'):
        layout(SimpleNamespace(log_file=log),r)


def test_code_family_ignores_question_variant():
    from d6a_summary import family_name
    assert family_name('code:CR2@a2')=='CR2'
    assert family_name('code:CR1')=='CR1'
