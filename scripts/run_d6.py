"""D6 reader experiments, decision D-074. Run from the project root."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from filelock import FileLock
import run_d4 as base
import run_d5 as dense
from run_d4 import D, R, Session, atomic_write_json
from pcm.readers import backend_identity

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results'
HOME = RESULT / 'D6_readers'
READERS = {'4b': 'reader_4b', '4b-2507': 'reader_4b_2507',
           '1p7b': 'reader_1p7b_gguf', '14b': 'reader_14b'}
TEXT = ['synth:S2_multikey', 'synth:S2_multivalue'] + [f'babilong:qa{i}' for i in range(1, 6)]
CORE = TEXT + ['code:CR1', 'code:CR2@a2']
SCREEN = TEXT + CORE[-1:]
GRID = [4096, 8192, 16384]
CAP = {'4b-2507': 25, '14b-128k': 15}
PILOT = 5


def config(reader):
    cfg = D.load_config()
    cfg['reader'] = reader
    cfg['_d3']['readers'].update(READERS)
    return cfg


def design(reader, budget=None):
    # kind, nominal length, N, page budget, tasks
    if budget is None:
        if reader != '1p7b':
            yield 'native', '8k', 100, None, CORE
        yield 'oracle', '128k', 50, None, SCREEN
        for b in GRID:
            for kind in ('pt', 'fr'):
                yield kind, '128k', 50, b, SCREEN
        return
    if reader == '1p7b':
        yield 'pt', '128k', 40, budget, TEXT
        return
    if reader == '14b':
        yield 'pt', '64k', 30, budget, CORE
        lengths = ['128k', '256k']
    else:
        lengths = ['16k', '32k', '64k', '128k', '256k']
    for length in lengths:
        yield 'pt', length, 100, budget, CORE
    if reader == '4b-2507':
        for length in ['512k', '1M']:
            yield 'pt', length, 50, budget, CORE


def cells(reader, budget=None):
    cfg = config(reader)
    for kind, length, n, b, tasks in design(reader, budget):
        for task in tasks:
            m = D.method_config(cfg, kind, task, ctx='long', page=512, budget=b)
            yield make(reader, kind, task, length, n, b, m)


def make(reader, kind, task, length, n, b, m):
    exp = 'E22_pair' if reader.startswith('4b') and kind != 'm1' else 'E23_ladder'
    return dict(reader=reader, exp=exp, kind=kind, task=task, length=length, n=n,
                budget=b, m=m, hash=R.method_hash(m))


def load(c, n, tc):
    xs = R.load_examples(c['task'], c['length'], n, 0, tc)
    if len({x['id'] for x in xs}) != n or len(xs) != n:
        raise ValueError(('panel size', c['task'], c['length'], n))
    return xs


def dense_plan(reader, tc):
    from transformers import AutoTokenizer
    cfg = dense.config()
    cfg['reader'] = reader
    cfg['d3']['readers'].update(READERS)
    probe_cfg = dense.method(cfg, 32768, 'f16', False)
    probe_cfg['backend'].pop('yarn_factor')
    probe = R.Native(probe_cfg)
    tok = AutoTokenizer.from_pretrained(probe.tokenizer_dir(), local_files_only=True)
    tok.model_max_length = 10**12
    probe.prep_tokenizer = tok
    prior = dense.read(RESULT / 'E21_dense_8b/plan.json')['cells']
    e16 = defaultdict(list)
    for row in dense.journal(RESULT / 'E16_vendor_yarn'):
        if row['status'] == 'ok':
            e16[row['task']].append(row['example_id'])
    native = reader == '4b-2507'
    small = reader == '1p7b'
    n = 40 if native or small else 30
    for length in ['64k', '128k']:
        if (small and length == '64k') or (reader == '4b' and length == '128k'):
            continue
        kv = 'f16' if small or length == '64k' else 'q8_0'
        for task in TEXT if small else CORE:
            print(reader, length, task, flush=True)
            xs = load(dict(task=task, length=length), n, tc)
            ids = [x['id'] for x in xs]
            ref = next(c for c in prior if c['kv'] == ('f16' if length == '64k' else 'q8_0') and c['task'] == task and c['length'] == length)
            expected = e16[task] if small else [x['id'] for x in ref['rows'][:n]]
            if sorted(ids) != sorted(expected):
                raise ValueError(('ID mismatch', reader, task, length))
            sizes = []
            for x in xs:
                parts = probe._segments(x, R.prompt_for(x, tc))
                sizes.append(sum(map(len, parts)) + probe.max_new(x))
            limit = max(sizes)
            if native and limit > 262144:
                raise ValueError('native overflow')
            m = dense.method(cfg, limit, kv, False)
            if native:
                m['backend'].pop('yarn_factor')
                m['name'] = f'm1n-{reader}-{m["window"]}-{kv}'
            c = make(reader, 'm1n' if native else 'm1', task, length, n, None, m)
            c.update(ids=ids, sizes=sizes, backend=backend_identity(m['backend']))
            yield c


def group(c):
    return '14b-128k' if c['reader'] == '14b' and c['length'] == '128k' else c['reader']


def selected(c, journal):
    return sorted((r for r in journal.values() if r['method_hash'] == c['hash'] and
                   r['task'] == c['task'] and r['length'] == c['length']), key=lambda r: r['index'] or 0)[:c['n']]


def choose(reader, journals):
    scores = defaultdict(list)
    for c in cells(reader):
        rows = selected(c, journals[c['exp']])
        if len(rows) != c['n'] or any(r['status'] != 'ok' for r in rows):
            raise ValueError(('incomplete screen or floor', reader, c['task'], c['kind']))
        if c['kind'] == 'pt':
            scores[c['budget']].extend(D.score_of(r) for r in rows)
    return max(GRID, key=lambda b: (mean(scores[b]), -b))


def frozen(path, obj):
    if path.exists():
        if dense.digest(dense.read(path)) != dense.digest(obj):
            raise ValueError(f'changed plan: {path}')
    else:
        atomic_write_json(path, obj)


def run_cell(c, pilot, tc, journals, session, retry, ledger, retried=False):
    log = journals[c['exp']]
    target = PILOT if pilot else c['n']
    existing = selected(c, log)[:target]
    if len(existing) == target and all(r['status'] == 'ok' for r in existing):
        validate(c, existing, pilot)
        return
    xs = load(c, target, tc)
    ids = [c['hash'] + ':' + x['id'] for x in xs]
    if 'ids' in c and [x['id'] for x in xs] != c['ids'][:target]:
        raise ValueError('dense panel changed')
    left = [x for x, i in zip(xs, ids) if log.get(i, {}).get('status') != 'ok']
    capped = 'ids' in c and group(c) in CAP
    key = group(c) if 'ids' in c else 'other'
    for batch in ([[x] for x in left] if capped else [left]):
        if capped and ledger[key] >= CAP[key] * 3600:
            if pilot:
                raise RuntimeError(f'{key} cap reached during pilot')
            print(key, 'cap reached, incomplete', c['task'], c['length'], flush=True)
            log.update((r['id'], r) for r in dense.journal(RESULT / c['exp']))
            return
        start = time.monotonic()
        try:
            inst = session.method_for(c['m'])
            R.run(c['m'], c['task'], c['length'], None, exp=c['exp'], examples=batch,
                  pilot=pilot, pilot_n=PILOT, retry_failed=retry, method=inst, cfg=tc)
            inst = session.current = None
        finally:
            ledger[key] += time.monotonic() - start
            atomic_write_json(HOME / 'elapsed.json', dict(ledger))
    log.update((r['id'], r) for r in dense.journal(RESULT / c['exp']))
    rows = [log[i] for i in ids]
    failed = [r for r in rows if r['status'] != 'ok']
    if retry and not retried and failed and all(is_reset(r) for r in failed):
        print('Retrying reset connections once', [r['example_id'] for r in failed], flush=True)
        return run_cell(c, pilot, tc, journals, session, retry, ledger, retried=True)
    validate(c, rows, pilot)


def is_reset(row):
    return (row['status'] == 'failed' and not row['git_dirty'] and
            'ServerError: /completion failed: [WinError 10054]' in str(row.get('error')))


def validate(c, rows, pilot):
    actual = {r['example_id'] for r in rows}
    if len(actual) != len(rows) or ('ids' in c and actual != set(c['ids'][:len(rows)])):
        raise ValueError('duplicate or changed panel')
    if any(r['status'] != 'ok' or r['git_dirty'] for r in rows):
        raise RuntimeError(f'incomplete {c["task"]} {c["length"]}, inspect journal')
    if pilot:
        from types import SimpleNamespace
        check = base.throughput_check(c, config(c['reader']), SimpleNamespace(cell=lambda _: rows))
        if check and check['slow']:
            raise RuntimeError(('throughput stop', c['reader'], check))


def make_plan():
    tc, _ = base.contexts({})
    plan = []
    for reader in READERS:
        print('Checking', reader, flush=True)
        plan.extend(dense_plan(reader, tc))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['plan', 'pilot', 'all', 'status'])
    ap.add_argument('--retry-failed', action='store_true')
    args = ap.parse_args()
    HOME.mkdir(parents=True, exist_ok=True)
    path = HOME / 'plan.json'
    if args.stage == 'plan':
        plan = make_plan()
        frozen(path, plan)
        print('Dense cells', len(plan), 'pairs planned', sum(c['n'] for c in plan))
        return
    plan = dense.read(path)
    for c in plan:
        if c['m']['backend'].get('yarn_factor', 0) > 4:
            print('Beyond 4x YaRN', c['reader'], c['length'], c['task'])
    journals = {exp: {r['id']: r for r in dense.journal(RESULT / exp)} for exp in ['E22_pair', 'E23_ladder']}
    elapsed = HOME / 'elapsed.json'
    ledger = defaultdict(float, dense.read(elapsed) if elapsed.exists() else {})
    print('Rows', {e: len(j) for e, j in journals.items()}, 'hours', {k: v / 3600 for k, v in ledger.items()})
    if args.stage == 'status':
        return
    if dense.digest(plan) != dense.digest(make_plan()):
        raise ValueError('dense plan drift')
    tc, _ = base.contexts({})
    screens = [c for reader in READERS for c in cells(reader)]
    session = Session()

    def run(batch, pilot):
        for c in batch:
            run_cell(c, pilot, tc, journals, session, args.retry_failed, ledger)

    try:
        run(plan, True)
        projection = HOME / 'dense_projection.json'
        if not projection.exists():
            hours = {k: ledger[k] / 3600 * next(c['n'] for c in plan if group(c) == k) / PILOT
                     for k in sorted({group(c) for c in plan})}
            frozen(projection, dict(hours=hours, plan=dense.digest(plan)))
        proj = dense.read(projection)
        if proj['plan'] != dense.digest(plan):
            raise ValueError('stale projection')
        eligible = []
        for k, h in proj['hours'].items():
            accepted = k not in CAP or (h <= 25 if k == '4b-2507' else h < 15)
            print(k, 'projected dense hours', round(h, 3), 'eligible', accepted)
            if accepted:
                eligible.extend(c for c in plan if group(c) == k)
        run(screens, True)
        print('Screen remaining hours (row timing only)', sum(
            mean(dense.seconds(r) for r in selected(c, journals[c['exp']])[:PILOT]) *
            (c['n'] - len(selected(c, journals[c['exp']]))) for c in screens) / 3600)
        if args.stage == 'pilot':
            return
        run(screens, False)
        choices = {r: choose(r, journals) for r in READERS}
        frozen(HOME / 'budgets.json', choices)
        print('B*', choices)
        for reader, b in choices.items():
            extension = list(cells(reader, b))
            run(extension, True)
            run(extension, False)
        R.release_readers()
        run(eligible, False)
        print('D6 collection finished. Check the projection, coverage and exclusions before analysis.')
    finally:
        R.release_readers()


if __name__ == '__main__':
    with FileLock(str(ROOT / 'logs' / 'd6.lock'), timeout=0):
        main()
