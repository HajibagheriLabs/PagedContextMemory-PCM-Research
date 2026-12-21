"""D-077. A completed train gate is required before any held-out row."""
import argparse
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import yaml
from filelock import FileLock
import run_d7 as d
from run_d4 import R, D, atomic_write_json
from pcm.demand import DemandCode, DemandText, parse
from pcm.health import preflight

ROOT = Path(__file__).resolve().parents[1]
C = yaml.safe_load((ROOT / 'configs/d8_demand.yaml').read_text(encoding='utf8'))
EXP = C['experiment']
HOME = ROOT / 'results' / EXP


def method(task, arm):
    m = D.method_config(d.CFG, 'pt', task, ctx='long', page=C['page'], budget=C['budget'])
    return dict(m, name='e25-' + arm, instruction=C['instructions'].get(arm),
                max_lookups=C['max_lookups'], final=C['final'])


def gate(groups):
    stats = {}
    for arm in C['instructions']:
        rows = groups[arm]
        turns = [t for r in rows for t in r['selection']['turns']]
        attempts = sum(t['attempt'] for t in turns)
        valid = sum(t['lookup'] is not None for t in turns)
        stats[arm] = dict(accuracy=mean(r['score'] for r in rows), valid=valid, attempts=attempts,
                          rate=valid/attempts if attempts else 0,
                          gain=100*mean(r['score']-b['score'] for r,b in zip(rows, groups['pt'], strict=True)))
    winner = max(stats, key=lambda v: (stats[v]['accuracy'], stats[v]['rate']))
    s = stats[winner]
    return dict(winner=winner, candidates=stats,
                proceed=s['rate'] >= C['min_valid'] and s['gain'] >= C['min_train_pp'])


def validate(r, x, arm, task, length):
    if r['status'] != 'ok' or r['git_dirty'] or r['example_id'] != x['id'] or (r['task'], r['length']) != (task, length):
        raise ValueError((r['id'], r.get('error'), r.get('reason')))
    ts = r['selection']['turns']
    limit = 0 if arm == 'pt' else C['max_lookups']
    assert 1 <= len(ts) <= limit+1 and r['prediction'] == ts[-1]['reply']
    assert R.metrics.score(r['prediction'], x) == r['score']
    assert sum(t['prompt'] for t in ts) == r['prompt_tokens']
    for i, t in enumerate(ts):
        expected = parse(t['reply']) if i < limit else (False, None)
        assert (t['attempt'], t['lookup']) == expected and bool(t['lookup']) == (i+1 < len(ts))
        assert t['prompt'] + x['max_new_tokens'] <= 32768
        if i:
            assert set(ts[i-1]['pages']) <= set(t['pages'])
            assert t['body'] <= ts[i-1]['body'] + C['budget']//2


def panel(split, arms, tc, args, methods):
    n = C[split + '_per_task']
    cells = [(t, *v) for t,v in C['train'].items()] if split == 'train' else [
        (t, l, C['seed']) for l in C['test_lengths'] for t in C['train']]
    log = d.latest(EXP)
    for pilot in (True, False):
        groups = {a: [] for a in arms}
        remaining = peak = 0.
        for task, length, seed in cells:
            xs = R.load_examples(task, length, n, seed, tc, split=split)
            if len(xs) != n or len({x['id'] for x in xs}) != n:
                raise ValueError('incomplete input')
            d.freeze(HOME / f"{split}-{task.split(':')[1]}-{length}.json", [x['id'] for x in xs])
            target = xs[:C['pilot']] if pilot else xs
            for arm in arms:
                m = method(task, arm)
                keys = d.ids(m, target)
                todo = [x for k,x in zip(keys,target) if log.get(k,{}).get('status') != 'ok']
                if todo:
                    key = m['method'], arm
                    if key not in methods:
                        cls = DemandCode if task.startswith('code:') else DemandText
                        inst = cls(m)
                        inst.setup()
                        methods[key] = inst
                    R.run(m, task, length, None, seed=seed, examples=todo, exp=EXP, pilot=pilot,
                          pilot_n=C['pilot'], retry_failed=args.retry_failed, method=methods[key], cfg=tc)
                    log = d.latest(EXP)
                rows = [log[k] for k in keys]
                for r,x in zip(rows,target):
                    validate(r,x,arm,task,length)
                if arm != 'pt':
                    for r,b in zip(rows,groups['pt'][-len(rows):]):
                        assert r['example_id'] == b['example_id']
                        assert r['selection']['turns'][0]['pages'] == b['selection']['turns'][0]['pages']
                groups[arm].extend(rows)
                if pilot:
                    perf = d.base.throughput_check({}, d.CFG, SimpleNamespace(cell=lambda _: rows))
                    if perf and perf['slow']:
                        raise RuntimeError(perf)
                    remaining += mean(d.io.seconds(r) for r in rows)*sum(log.get(k,{}).get('status') != 'ok' for k in d.ids(m,xs))
                    peak = max(peak, max(r.get('peak_vram_gib') or 0 for r in rows))
                    print(task, length, arm, perf, flush=True)
        if pilot:
            print(split, 'projected remaining hours', round(remaining/3600,3), 'peak GiB', peak, flush=True)
            if args.stage == 'pilot':
                return None
    return groups


def main(args):
    HOME.mkdir(parents=True, exist_ok=True)
    preflight()
    tc, _ = d.base.contexts({})
    methods = {}
    train = panel('train', ['pt', *C['instructions']], tc, args, methods)
    if train is None:
        return
    decision = gate(train)
    d.freeze(HOME / 'gate.json', decision)
    print('TRAIN', decision, flush=True)
    test = None
    if decision['proceed'] and args.stage == 'all':
        test = panel('test', ['pt', decision['winner']], tc, args, methods)
    if not decision['proceed'] or test:
        from d8_summary import report
        report(train, decision, test, C, HOME)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('pilot', 'train', 'all'), required=True)
    parser.add_argument('--retry-failed', action='store_true')
    with FileLock(str(ROOT / 'logs/d8.lock'), timeout=0):
        try:
            main(parser.parse_args())
        finally:
            R.release_readers()
