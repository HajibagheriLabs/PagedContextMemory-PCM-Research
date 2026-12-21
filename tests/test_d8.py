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


def test_two_turn_limit():
    from types import SimpleNamespace
    import numpy as np
    import torch
    from pcm.demand import DemandText

    class Fake(DemandText):
        def __init__(self):
            self.config = dict(instruction='x', max_lookups=2)
            self.budget = 4
            self.per_page = 1
            self.gap_ids = torch.tensor([0])
            self.outputs = iter(['LOOKUP: a', 'LOOKUP: b', 'answer'])

        def select(self, p):
            return dict(kept_pages=[2], kept=[2], timings={}, extra={})

        def ranked(self, p, query):
            return [1,0]

        def _generate(self, ex, ids):
            return next(self.outputs), dict(new_tokens=2, prompt_tok_per_s=42.)

        def ids_shas(self, ex, ids):
            return {}

        def sync(self):
            pass

        def window_size(self):
            return 10

    units = SimpleNamespace(ids=np.arange(6), n_units=3, bounds=np.arange(0,7,2), sizes=np.array([2,2,2]))
    p = dict(units=units, example=dict(max_new_tokens=2,task='qa2'), prefix=torch.tensor([7]),
             instruction=torch.tensor([8]), final=torch.tensor([9]))
    r = Fake().execute(p)
    assert r['prediction'] == 'answer' and r['prompt_tokens'] == 4+6+8
    assert [t['pages'] for t in r['selection']['turns']] == [[2], [1,2], [0,1,2]]
    assert r['timings']['new_tokens'] == 6


def test_paired_costs():
    from d8_summary import contrast, costs
    rows = [dict(example_id=str(i),task='babilong:qa2',length='128k',score=1,
                 timings=dict(new_tokens=4,total_s=5,prepare_s=1),prompt_tokens=8,
                 selection=dict(turns=[dict(turn=1,prompt=3,seconds=2,generation=dict(new_tokens=2),
                                           attempt=True,lookup='key'),
                                       dict(turn=2,prompt=5,seconds=3,generation=dict(new_tokens=2),
                                            attempt=False,lookup=None)])) for i in range(5)]
    stats = contrast(rows,[dict(r,score=0) for r in rows],dict(seed=0,bootstrap=100))
    assert stats['lo'] == stats['hi'] == stats['gain'] == 100
    info = costs(rows)
    assert info['lookups'] == 1 and info['seconds'] == 6
    assert info['prompt'] == 8 and info['output'] == 4
    assert sum(x['prompt'] for x in info['turns']) == 40
