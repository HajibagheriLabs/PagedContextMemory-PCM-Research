"""D-076. Screen first, then all answer pilots and the fixed E24 panel."""
import argparse
import copy
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from filelock import FileLock
import run_d4 as base
import run_d5 as io
from run_d4 import R, D, atomic_write_json
from pcm.index.code_graph import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results'
SCREEN, ANSWERS = 'E24_screen', 'E24_graph'
HOME = RESULT / SCREEN
CR = ('code:CR1', 'code:CR2@a2', 'code:CR3')
PANELS = [(t, l) for l in ('128k', '256k') for t in CR] + [('infbench:code_run', 'full')]
CFG = D.load_config()
N, PILOT = 100, 5


def method(variant=None):
    m = D.method_config(CFG, 'pt', CR[0], ctx='long', page=512, budget=16384)
    if variant is None:
        return dict(m, name='e24-screen', selection_only=True, variants=list(VARIANTS))
    if variant not in VARIANTS:
        raise ValueError(variant)
    return dict(m, name='e24-' + variant, code_variant=variant)


class Screen(R.PCMCode):
    """One preparation per document/question, six independently expanded selections."""
    def execute(self, prepared):
        if self.model is not None or not self.config['selection_only']:
            raise RuntimeError('screen cannot use a reader')
        variants = {}
        first = None
        for v in VARIANTS:
            arm = copy.copy(self)
            arm.config = dict(self.config, code_variant=v)
            start = time.perf_counter()
            result = R.PCMCode.execute(arm, prepared)
            if first is None:
                first = result
            info = result['selection']
            variants[v] = dict(pages=info['pages'], hops=info['hops'], cost=info['kept_cost'],
                               prompt=result['prompt_ids_sha'], tokens=result['prompt_tokens'],
                               seconds=time.perf_counter() - start, timings=result['timings'])
        first['selection']['variants'] = variants
        return first


def latest(exp):
    return {r['id']: r for r in io.journal(RESULT / exp)}


def ids(m, examples):
    h = R.method_hash(m)
    return [h + ':' + x['id'] for x in examples]


def validate(rows, v, screen):
    for r in rows:
        if r['status'] != 'ok' or r['git_dirty']:
            raise RuntimeError((r['id'], r.get('error'), r.get('reason'), r['git_dirty']))
        info = r['selection']
        if v is None:
            if not r.get('selection_only') or r['prediction'] is not None or set(info['variants']) != set(VARIANTS):
                raise ValueError('invalid reader-free screen')
            for arm in info['variants'].values():
                if not arm['hops'] or arm['cost'] > 16384:
                    raise ValueError(('screen evidence or budget', r['id']))
        else:
            if r['score'] is None or info['kept_cost'] > 16384:
                raise ValueError(('invalid answer', r['id']))
            if r['task'] in CR:
                ref = screen[r['example_id']]['selection']['variants'][v]
                if (r['prompt_ids_sha'], info['pages'], info['hops']) != (ref['prompt'], ref['pages'], ref['hops']):
                    raise ValueError(('screen drift', r['id']))


def freeze(path, data):
    if path.exists():
        if io.read(path) != data:
            raise ValueError(('panel changed', path))
    else:
        atomic_write_json(path, data)


def examples(t, l, tc):
    xs = R.load_examples(t, l, N, 0, tc)
    if len(xs) != N or len({x['id'] for x in xs}) != N:
        raise ValueError((t, l, len(xs)))
    return xs


def run_stage(stage, retry):
    tc, _ = base.contexts({})
    is_screen = stage == 'screen'
    exp = SCREEN if is_screen else ANSWERS
    variants = [None] if is_screen else VARIANTS
    panels = PANELS[:-1] if is_screen else PANELS
    screen = {}
    if not is_screen:
        screen = check_screen()
    log = latest(exp)
    session = base.Session()
    methods = {}
    for pilot in (True, False):
        remaining, peak = 0., 0.
        for task, length in panels:
            xs = examples(task, length, tc)
            panel = [x['id'] for x in xs]
            freeze(HOME / (task.split(':')[1] + '-' + length + '.json'), panel)
            for v in variants:
                m = method(v)
                target = xs[:PILOT] if pilot else xs
                keys = ids(m, target)
                pending = [x for i, x in zip(keys, target) if log.get(i, {}).get('status') != 'ok']
                for attempt in range(2):
                    if not pending:
                        break
                    if v not in methods:
                        if is_screen:
                            inst = Screen(m)
                            inst.setup()
                        else:
                            inst = session.method_for(m)
                        methods[v] = inst
                    R.run(m, task, length, None, examples=pending, exp=exp, pilot=pilot, pilot_n=PILOT,
                          retry_failed=retry, method=methods[v], cfg=tc,
                          answer_from=[] if is_screen else ['E19_decomposition', 'E20_grid'])
                    log = latest(exp)
                    bad = [log[i] for i in keys if log[i]['status'] != 'ok']
                    if not retry or not bad or not all('[WinError 10054]' in str(r.get('error')) for r in bad):
                        break
                    pending = [x for i, x in zip(keys, target) if log[i]['status'] != 'ok']
                rows = [log[i] for i in keys]
                validate(rows, v, screen)
                if pilot:
                    if not is_screen:
                        perf = base.throughput_check({}, CFG, SimpleNamespace(cell=lambda _: rows))
                        if perf and perf['slow']:
                            raise RuntimeError(('throughput', task, v, perf))
                    sec = mean(io.seconds(r) for r in rows)
                    remaining += sec * sum(log.get(i, {}).get('status') != 'ok' for i in ids(m, xs))
                    peak = max(peak, max(r.get('peak_vram_gib') or 0 for r in rows))
            print('Checked', exp, task, length, len(target), flush=True)
        if pilot:
            print('Projected remaining row hours', round(remaining / 3600, 3), 'peak GiB', round(peak, 2))
            if stage == 'pilot':
                return
    if is_screen:
        check_screen()
    print(exp, 'complete', len(log), flush=True)


def check_screen():
    log = latest(SCREEN)
    expected = {R.method_hash(method()) + ':' + i for t, l in PANELS[:-1]
                for i in io.read(HOME / (t.split(':')[1] + '-' + l + '.json'))}
    if len(expected) != 600 or set(log) != expected:
        raise ValueError('missing or unexpected selections')
    validate(log.values(), None, {})
    return {r['example_id']: r for r in log.values()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['screen', 'pilot', 'answers'])
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    with FileLock(str(ROOT / 'logs/d7.lock'), timeout=0):
        HOME.mkdir(parents=True, exist_ok=True)
        try:
            run_stage(args.stage, args.retry_failed)
        finally:
            R.release_readers()
