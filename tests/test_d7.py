"""CPU checks of D-076 ranking and selection/answer alignment."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_d7 as d
from pcm.index import code_graph as G


def test_graph_orders():
    base = np.arange(14)
    g = SimpleNamespace(n_units=14, idf=np.ones(3), ident_index=lambda: {'start': 0},
                        uses_in=lambda u: {0: [0], 13: [1], 12: [2], 10: [0]}.get(u, []),
                        defs_of=lambda i: [13-i])
    for h in (1, 2, 3):
        order = G.rerank('def' + str(h), base, None, g, 'start')
        assert list(order[:8+h]) == list(range(8)) + [13, 12, 11][:h]
        assert sorted(order) == list(base)
    assert G.rerank('callers', base, None, g, 'start')[8] == 10
    assert np.array_equal(G.rerank('none', base, None, None, ''), base)
    with pytest.raises(ValueError):
        G.rerank('other', base, None, g, '')


def test_variants():
    assert len({d.R.method_hash(d.method(v)) for v in d.VARIANTS}) == 6
    assert d.method()['selection_only']
    assert all(d.method(v)['budget'] == 16384 for v in d.VARIANTS)
    assert len(d.PANELS) == 7
    with pytest.raises(ValueError):
        d.method('unexpected')


def test_alignment():
    arm = dict(prompt='sha', pages=[1], hops=[[0, 1]])
    row = dict(task=d.CR[1], status='ok', git_dirty=False, score=0, id='h:x', example_id='x',
               prompt_ids_sha='sha', selection=dict(arm, kept_cost=16384))
    ref = {'x': {'selection': {'variants': {'none': arm}}}}
    d.validate([row], 'none', ref)
    with pytest.raises(ValueError, match='drift'):
        d.validate([dict(row, prompt_ids_sha='wrong')], 'none', ref)
    with pytest.raises(RuntimeError):
        d.validate([dict(row, git_dirty=True)], 'none', ref)


def test_h13_joint_thresholds():
    import d7_summary as s
    assert s.holds(dict(diff=.05, lo=.001), dict(diff=-.02))
    assert not s.holds(dict(diff=.05, lo=0), dict(diff=0))
    assert not s.holds(dict(diff=.049, lo=.01), dict(diff=0))
    assert not s.holds(dict(diff=.06, lo=.01), dict(diff=.021))


def test_paired_documents():
    import d7_summary as s
    rows = [dict(task=d.CR[1], length=l, index=0, example_id=l, question='q', answers=['a'],
                 score=0, benchmark='code') for l in ('128k', '256k')]
    result = s.contrast([dict(r, score=1) for r in rows], rows)
    assert result['clusters'] == 2 and result['lo'] == 1 and result['wins'] == 2
    for invalid in [rows[::-1], rows[:1], [rows[0], rows[0]]]:
        with pytest.raises(ValueError):
            s.contrast(invalid, rows)


def test_displacement():
    import d7_summary as s
    baseline = dict(pages=[1, 2, 3], prompt='x')
    graph = dict(pages=[3, 4], prompt='y', cost=1200, timings={})
    m = s.movement(dict(variants=dict(none=baseline, def1=graph), evidence_pages=[2, 4]), 'def1')
    assert (m['evicted'], m['added']) == (2, 1)
    assert m['evicted_gold'] == m['added_gold'] == 1
