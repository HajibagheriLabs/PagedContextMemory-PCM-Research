"""Validate the completed E21 panel and calculate supplementary diagnostics for D5."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from statistics import mean, median
import json
import math

import run_d5 as d
import d4_summary as d4
from pcm import cost
from pcm.eval.metrics import cluster_bootstrap
from pcm.tasks.code.questions import name_set_scores


def require(condition, label):
    if not condition:
        raise ValueError(label)


def checkpoint(folder, plan, rows, ledger):
    root = folder / 'before_full_resume'
    rec = d.read(root / 'checkpoint.json')
    require(rec['plan'] == d.digest(plan), 'checkpoint plan')
    require(sha256((root / 'env.json').read_bytes()).hexdigest() == rec['environment_sha256'], 'environment')
    for name, prefix in rec['journal_prefixes'].items():
        data = (folder / name).read_bytes()[:prefix['bytes']]
        require(sha256(data).hexdigest() == prefix['sha256'], name)
    last = rows[rec['saved'] - 1]
    first = rows[rec['saved']]
    require(last['timestamp_utc'] == rec['last_answer_utc'] and len(rows) - rec['saved'] == rec['missing'], 'boundary')
    at = rec['usage_entries']
    require(ledger[at - 1]['index'] == last['index'] and ledger[at]['index'] == first['index'], 'usage boundary')
    # Upper bound, not an estimate of GPU time. Includes all outage and idle time and the first resumed answer.
    gap = math.ceil((ledger[at]['id'] - ledger[at - 1]['id']) / 1e9)
    pilot = d.read(folder / 'pilot_recovery.json')['reserve_seconds']
    seconds = sum(x['seconds'] for x in ledger)
    return dict(ledger_seconds=seconds, pilot_reserve_seconds=pilot, gap_bound_seconds=gap,
                accounted_hours=(seconds + pilot) / 3600, upper_hours=(seconds + pilot + gap) / 3600,
                last_before=last['id'], first_after=first['id'], peak_gib=max(x['peak_gib'] for x in ledger))


def stats(rows, cfg):
    clusters = [d4.cluster_of_row(x) for x in rows]
    scores = [x['score'] for x in rows]
    b = cfg['bootstrap']
    ci = cluster_bootstrap(scores, clusters, n_resamples=b['resamples'], seed=b['seed'], ci=b['ci'])
    hits = [x for x in rows if x['timings']['stop'] == 'length']
    return dict(ci, seconds=mean(map(d.seconds, rows)), at_limit=len(hits),
                limit_correct=sum(x['score'] for x in hits), prompt=sum(x['prompt_tokens'] for x in rows),
                new_tokens=mean(x['timings']['new_tokens'] for x in rows))


def code_diagnostic(cfg, length, rows):
    examples = d.examples(cfg, 'code:CR3', length, len(rows), d.load_task_config())
    values = []
    extra = 0
    for r, ex in zip(rows, examples, strict=True):
        v = name_set_scores(r['prediction'], ex)
        require(r['example_id'] == ex['id'] and v['exact'] == r['score'], r['id'])
        values.append(v)
        if r['timings']['stop'] == 'length' and set(v['predicted']) - set(ex['answers']):
            extra += 1
    return dict(precision=mean(v['precision'] for v in values), recall=mean(v['recall'] for v in values),
                cut_with_extras=extra)


def resources(rows, cfg, indexed):
    reader = cost.reader_config(cfg['d3']['readers'][cfg['reader']])
    embedder = cost.reader_config('embedder')
    counts = Counter(map(d4.cluster_of_row, rows))
    costs = [cost.question_cost(reader, r['prompt_tokens'], r['timings']['new_tokens'],
                                r['length_tokens'] if indexed else None, embedder, counts[d4.cluster_of_row(r)])
             for r in rows]
    rec = stats(rows, cfg)
    rec.update({k: mean(v[k] for v in costs) for k in costs[0]})
    if not indexed:
        rec['prefilled'] = sum(r['timings']['prompt_n'] for r in rows)
        # Subtract work on the already computed prefix, retaining attention from new tokens to that prefix.
        rec['reader_after_reuse'] = mean(c['reader_flops'] - cost.forward_flops(reader, r['timings']['cached_tokens'])
                                         for r, c in zip(rows, costs, strict=True))
    return rec


def plot(folder, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = ['All tasks', 'S2', 'BABILong', 'CR1', 'CR2']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.subplots_adjust(left=.13, right=.97, bottom=.20, top=.73, wspace=.12)
    fig.text(.03, .90, 'PCM-T gains on CR1 but loses on CR2', size=17, weight='bold', color='#163048')
    fig.text(.03, .83, 'PCM-T minus dense YaRN, percentage points with paired 95% intervals', size=11)
    for ax, length in zip(axes, ('64k', '128k')):
        ax.set_title(length.upper(), weight='bold', loc='left', color='#163048')
        ax.axvline(0, color='#42586b', lw=1.1)
        for i, label in enumerate(labels):
            v = comparisons[length if i == 0 else label + ' ' + length]
            color = '#163048' if i == 0 else '#00786e' if v['diff'] >= 0 else '#b9491d'
            ax.plot([100*v['lo'], 100*v['hi']], [i, i], lw=2.3, color=color)
            ax.scatter(100*v['diff'], i, s=52, edgecolors='white', color=color, zorder=3)
        ax.set(yticks=range(5), yticklabels=labels if ax == axes[0] else ['']*5,
               xlim=(-52, 52), ylim=(4.6, -.6), xticks=[-40, -20, 0, 20, 40])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dfe6ea')
    fig.text(.13, .046, 'Negative values favor dense YaRN. Each length includes 360 matched questions in 320 clusters.', size=10)
    fig.savefig(folder / 'paired.png', dpi=180)
    plt.close(fig)


def main():
    cfg = d.config()
    folder = d.ROOT / 'results' / cfg['exp']
    plan, proj, summary = [d.read(folder / name) for name in ('plan.json', 'projection.json', 'summary.json')]
    require(d.digest(cfg) == plan['config_sha256'] and d.digest(plan) == proj['plan'], 'plan')
    cells = plan['cells']
    rows = d.journal(folder)
    ledger = list(d.JsonlLog(folder / 'usage.jsonl').rows())
    history = list(d.JsonlLog(folder / 'env_history.jsonl').rows())
    n = proj['n']
    check = d.coverage(cells, rows, n, cfg)
    require(check['complete'] and len(rows) == check['expected'], check)
    require(check == d.read(folder / 'audit_full.json'), 'saved coverage')
    require(all(x['git_dirty'] is False for x in history + rows), 'unclean source')
    commits = Counter(x['git_commit'] for x in rows)
    require(set(commits) == {x['git_commit'] for x in history}, 'source commits')
    time = checkpoint(folder, plan, rows, ledger)
    require(time['upper_hours'] <= cfg['cap_hours'], 'runtime')
    expected = Counter((b[0]['hash'], b[0]['task'], i) for b in d.groups(cells)
                       for i in range(d.target(b[0], n, cfg)))
    require(expected == Counter((x['method'], x['task'], x['index']) for x in ledger), 'ledger')
    by_id = {r['id']: r for r in rows}
    base = d4.load_config()
    ref = d.read('results/D4_extension_8b/summary.json')
    pool = d4.Pool(base, names=[base['e19']['exp'], base['e20']['exp']])
    out = dict(commits=dict(commits), environment_records=len(history), ledger_entries=len(ledger), runtime=time,
               cells={}, paired={}, resources={}, code={}, kv={}, ecl={}, pt_commits={})
    samples = defaultdict(list)
    prompt_ids = {}
    pt_commits = Counter()
    for c in cells:
        length, task, kv = c['length'], c['task'], c['kv']
        key = f'{length} {task} {kv}'
        require(d.read(folder / 'methods' / (c['hash'] + '.json')) == c['m'], key)
        panel = c['rows'][:d.target(c, n, cfg)]
        cell = [by_id[d.row_id(c, item)] for item in panel]
        for i, (r, item) in enumerate(zip(cell, panel, strict=True)):
            t = r['timings']
            require((r['method_hash'], r['task'], r['length'], r['example_id']) ==
                    (c['hash'], task, length, item['id']), r['id'])
            require(r['pilot'] == (i < cfg['pilot_n']), r['id'])
            require(r['prompt_tokens'] == item['tokens'] == t['prompt_n'] + t['cached_tokens'], r['id'])
            require(t['new_tokens'] <= item['budget'] and item['tokens'] + item['budget'] <= c['m']['window'], key)
            if task.startswith('code:') and task != 'code:CR1':
                require(t['prompt_n'] <= item['tokens'] - item['prefix'] + 1, r['id'])
            require(r['prompt_ids_sha'] and prompt_ids.setdefault(item['id'], r['prompt_ids_sha']) == r['prompt_ids_sha'], key)
        v = stats(cell, cfg)
        prefill = [r['timings']['prompt_n'] for r in cell]
        v.update(prefill_range=[min(prefill), max(prefill)], prefilled=sum(prefill),
                 median_speed=median(r['timings']['prompt_tok_per_s'] for r in cell),
                 factor=c['m']['backend']['yarn_factor'], budget=panel[0]['budget'],
                 peak_gib=max(x['peak_gib'] for x in ledger if x['method'] == c['hash']))
        out['cells'][key] = v
        require(math.isclose(v['mean'], summary['cells'][key]['accuracy']), key)
        if task in cfg['diagnostics']:
            out['code'][length] = code_diagnostic(cfg, length, cell)
            continue
        if length in cfg['lengths'] and kv != cfg['lengths'][length][0]:
            main_cell = next(a for a in cells if (a['length'], a['task'], a['kv']) ==
                             (length, task, cfg['lengths'][length][0]))
            higher = [by_id[d.row_id(main_cell, item)] for item in panel]
            out['kv'][key] = dict(gains=sum(x['score'] > y['score'] for x, y in zip(cell, higher)),
                                  losses=sum(x['score'] < y['score'] for x, y in zip(cell, higher)),
                                  changed=sum(x['prediction'] != y['prediction'] for x, y in zip(cell, higher)))
            continue
        pt = d4.method_rows(base, pool, ref['settings'], 'P-T', task, length)
        for r in cell:
            z = pt[r['example_id']]
            require(z['status'] == 'ok' and z['git_dirty'] is False, z['id'])
            for k in ('task', 'length', 'question', 'answers', 'length_tokens'):
                require(r[k] == z[k], (k, r['id']))
            pt_commits[z['git_commit']] += 1
            labels = ('external',) if length == 'full' else ('pooled', length, length + ' ' + task)
            for label in labels:
                samples[label].append((z, r))
    out['pt_commits'] = dict(pt_commits)
    for label, pairs in samples.items():
        pt_rows, dense = zip(*pairs)
        wins = sum(a['score'] > b['score'] for a, b in pairs)
        losses = sum(a['score'] < b['score'] for a, b in pairs)
        out['paired'][label] = dict(wins=wins, losses=losses, pt=stats(pt_rows, cfg), m1=stats(dense, cfg))
        if label.endswith(' code:CR2@a2'):
            evidence = {}
            for category in ('all', 'partial'):
                group = [(x, y) for x, y in pairs if (x['evidence_recall'] == 1) == (category == 'all')]
                require(all(x['evidence_recall'] is not None for x, _ in group), label)
                evidence[category] = dict(n=len(group), pt=sum(x['score'] for x, _ in group),
                                          dense=sum(y['score'] for _, y in group))
            out['paired'][label]['evidence'] = evidence
        if label in summary['comparisons']:
            h = summary['comparisons'][label]
            require(math.isclose(h['diff'], mean(a['score'] - b['score'] for a, b in pairs), abs_tol=1e-12), label)
            out['resources'][label] = dict(pt=resources(pt_rows, cfg, True), m1=resources(dense, cfg, False))
    for family, e in summary['ecl'].items():
        ref_ecl = ref['ecl90'][family]
        cutoff = max(ref_ecl['floor'], ref_ecl['threshold'])
        past = None
        for length in ('8k', '16k', '32k', '64k', '128k'):
            value = e['dense_curve'].get(length)
            if value is None or value < ref_ecl['threshold'] - 1e-12 or value <= ref_ecl['floor'] + 1e-12:
                break
            past = length
        require(past == e['dense'] and e['pt'] == ref_ecl['ecl'], family)
        out['ecl'][family] = dict(cutoff=cutoff, pt_curve=ref_ecl['curve'], **e)
    d.atomic_write_json(folder / 'diagnostics.json', out)
    plot(folder, summary['comparisons'])
    print(check, time)


if __name__ == '__main__':
    main()
