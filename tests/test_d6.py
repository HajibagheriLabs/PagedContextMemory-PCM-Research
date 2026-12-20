"""D6 protocol and resume guards. No inference."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_d6 as d


def test_design():
    for reader, n in zip(d.READERS, [4500, 5400, 280, 2070]):
        panel = list(d.cells(reader, 8192))
        assert sum(c['n'] for c in panel) == n
        assert all(c['m']['backend']['reader'] == d.READERS[reader] for c in panel)
        assert all(c['m']['budget'] == 8192 for c in panel)
        for c in panel:
            d.R.make_method(c['m'])
        if reader == '1p7b':
            assert {c['task'] for c in panel} == set(d.TEXT)


def test_screen():
    for reader in d.READERS:
        panel = list(d.cells(reader))
        assert len(panel) == (56 if reader == '1p7b' else 65)
        for c in panel:
            d.R.make_method(c['m'])
        assert {c['budget'] for c in panel if c['kind'] == 'fr'} == set(d.GRID)
        assert len({(c['hash'], c['task']) for c in panel}) == len(panel)


def test_choice_and_missing():
    rows = {}
    for c in d.cells('4b'):
        for i in range(c['n']):
            rows[c['hash'], c['task'], i] = dict(index=i, method_hash=c['hash'], task=c['task'],
                length=c['length'], status='ok', score=int(c['budget'] != 4096))
    assert d.choose('4b', {'E22_pair': rows}) == 8192
    rows.popitem()
    with pytest.raises(ValueError):
        d.choose('4b', {'E22_pair': rows})


def test_freeze(tmp_path):
    p = tmp_path / 'panel.json'
    d.frozen(p, [1])
    d.frozen(p, [1])
    with pytest.raises(ValueError):
        d.frozen(p, [2])


def test_pairing():
    import d6_summary as s
    r = dict(task=d.TEXT[0], length='128k', question='q', answers=['a'], index=1,
             status='ok', score=1., git_dirty=False, example_id='x', prompt_tokens=12)
    record = s.paired([r], [dict(r, prompt_tokens=6)], 1)
    assert record['lo'] == 0 and record['right_over_left_tokens'] == .5
    for bad in [[], [dict(r, question='other')], [dict(r, example_id='y')], [dict(r, git_dirty=True)]]:
        with pytest.raises(ValueError):
            s.paired([r], bad, 1)
    with pytest.raises(ValueError):
        s.paired([r, r], [r, r], 2)


def test_resume(monkeypatch):
    c = next(d.cells('4b'))
    monkeypatch.setattr(d.base, 'throughput_check', lambda *a: {'slow': True})
    rows = {i: dict(method_hash=c['hash'], task=c['task'], length=c['length'], index=i,
                    example_id=str(i), status='ok', git_dirty=False) for i in range(5)}
    with pytest.raises(RuntimeError, match='throughput'):
        d.run_cell(c, True, {}, {c['exp']: rows}, None, True, {})


def test_curves():
    import d6_summary as s
    reader = '4b-2507'
    logs = {'E22_pair': {}}
    for c in list(d.cells(reader)) + list(d.cells(reader, 4096)):
        for i in range(c['n']):
            key = c['hash'], c['task'], c['length'], i
            logs['E22_pair'][key] = dict(method_hash=c['hash'], task=c['task'], length=c['length'],
                index=i, example_id=str(i), status='ok', git_dirty=False, prompt_tokens=123,
                timings=dict(total_s=1, prepare_s=.1), score=int(c['kind'] != 'native' or c['task'] not in ('code:CR1', 'babilong:qa3')))
    panel = s.curves(reader, 4096, logs, [])
    assert not panel['ecl']['CR1']['through_1M']
    assert not panel['floors']['babilong:qa3']['passed']
    assert panel['ecl']['BABILong']['eligible']
    assert panel['ecl']['S2']['through_1M']
    assert s.ladder(reader, logs, {}, [])['S2']['window'] == 16384
    assert s.window({b: dict(fr=float(b != 8192), m3t=1) for b in d.GRID}) == 4096


@pytest.mark.parametrize('recover', [True, False])
def test_connection_retry(monkeypatch, recover):
    from collections import defaultdict
    from types import SimpleNamespace
    c = next(d.cells('4b'))
    c['n'] = 2
    log, calls = {}, []
    def fake(*args, examples, **kwargs):
        calls.append([x['id'] for x in examples])
        for x in examples:
            i = x['id']
            key = c['hash'] + ':' + i
            ok = i == '0' or (recover and len(calls) == 2)
            log[key] = dict(id=key, example_id=i, index=int(i), method_hash=c['hash'],
                            task=c['task'], length=c['length'], git_dirty=False,
                            status='ok' if ok else 'failed',
                            error='ServerError: /completion failed: [WinError 10054]')
    monkeypatch.setattr(d, 'load', lambda *args: [dict(id='0'), dict(id='1')])
    monkeypatch.setattr(d.R, 'run', fake)
    monkeypatch.setattr(d.dense, 'journal', lambda path: list(log.values()))
    monkeypatch.setattr(d, 'atomic_write_json', lambda *args: None)
    args = (c, False, {}, {c['exp']: {}}, SimpleNamespace(method_for=lambda m: None), True, defaultdict(float))
    if recover:
        d.run_cell(*args)
    else:
        with pytest.raises(RuntimeError, match='incomplete'):
            d.run_cell(*args)
    assert calls == [['0', '1'], ['1']]
