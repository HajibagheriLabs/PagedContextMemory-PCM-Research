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
