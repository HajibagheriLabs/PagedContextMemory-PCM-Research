import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_d8 import gate, method
from pcm.demand import extend, parse


@pytest.mark.parametrize('reply, expected', [
    (' LOOKUP: missing_fn\n', (True, 'missing_fn')),
    ('LOOKUP: <words to search for>', (True, None)),
    ('lookup: cat', (True, None)), ('LOOKUP:', (True, None)),
    ('LOOKUP: cat\nanswer', (True, None)), ('Paris', (False, None))])
def test_parse(reply, expected):
    assert parse(reply) == expected


def test_pages():
    assert extend([3], [3, 2, 0, 1], lambda p: [p], lambda xs: len(xs)*3, 7) == ([2, 3], [2, 3])


def test_gate():
    def rows(delta, attempts, valid):
        return [dict(score=int(i < delta), selection=dict(turns=[dict(attempt=i < attempts,
                    lookup='x' if i < valid else None)])) for i in range(30)]
    groups = dict(pt=rows(0,0,0), direct=rows(1,2,1), bridge=rows(1,2,1))
    assert gate(groups)['winner'] == 'direct' and gate(groups)['proceed']
    for args in [(0,2,2), (1,3,1), (1,0,0)]:
        groups['direct'] = groups['bridge'] = rows(*args)
        assert not gate(groups)['proceed']


def test_method():
    assert method('code:CR2@a2','pt')['method'] == 'pcm_code'
    assert method('babilong:qa2','bridge')['backend']['cache_prompt'] is False
