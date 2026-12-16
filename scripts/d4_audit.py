"""Audit D4 coverage, account for generated tokens and shared documents, and plot E19."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from statistics import mean

import d4_summary as D
from pcm import cost


def audit(cfg, pool, s):
    core, st = s['core'], s['settings']
    b, theta, cap = st['bstar'], st['theta'], st['max_budget']
    plans = {
        'e19': D.cells_e19(cfg, pool, core),
        'tune': D.cells_tune(cfg, core, b, cap),
        'e19pa': D.cells_e19_pa(cfg, core, theta, cap),
        'e20': D.cells_e20(cfg, pool, s['tasks'], b, theta, cap),
    }
    out = {}
    for stage, cells in plans.items():
        for c in cells:
            rows = pool.cell(c['mcfg'], c['task'], c['length'], c['split'])
            chosen = D.first_n(rows, c['n'])
            if len(chosen) != c['n'] or any(r['status'] != 'ok' for r in chosen.values()):
                raise ValueError((stage, c['task'], c['length'], c['kind'], len(chosen), c['n']))
        out[stage] = dict(cells=len(cells), requested=sum(c['n'] for c in cells))
    logs = {}
    for exp in D.exps(cfg)[-3:]:
        folder = D.REPO_ROOT / 'results' / exp
        with (folder / 'runs.jsonl').open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        last = {r['id']: r['status'] for r in rows}
        if set(last.values()) != {'ok'}:
            raise ValueError(exp)
        with (folder / 'projections.jsonl').open(encoding='utf-8') as stream:
            peaks = [v for line in stream for v in json.loads(line).get('vram', {}).values()]
        logs[exp] = dict(attempts=len(rows), final=len(last), failed=sum(r['status'] == 'failed' for r in rows),
                         pilot_device_gib=max(peaks, default=None), python_gib=max(r.get('peak_vram_gib') or 0 for r in rows))
    return dict(plans=out, logs=logs)


def question_costs(cfg, pool, s):
    """Equal task weights. Share each index within a method and length across code questions."""
    reader = cost.reader_config(cfg['_d3']['readers'][cfg['reader']])
    embedder = cost.reader_config('embedder')
    groups = defaultdict(dict)
    for task, methods in s['grid'].items():
        for method, lengths in methods.items():
            for length, rec in lengths.items():
                if method == 'N0' and '@' in task:
                    rows = D.first_n(pool.cell(D.method_config(cfg, 'native', task, 'short'), task, length), 100)
                else:
                    rows = D.method_rows(cfg, pool, s['settings'], method, task, length)
                if len(rows) != rec['rows']:
                    raise ValueError((task, method, length, 'missing rows'))
                rows = {k: r for k, r in rows.items() if r['status'] != 'skipped'}
                if len(rows) != rec['n'] or any(r['status'] != 'ok' for r in rows.values()):
                    raise ValueError((task, method, length))
                groups[f'{method} {length}'][task] = list(rows.values())
    result = {}
    for key, tasks in sorted(groups.items()):
        indexed = key.split()[0] in ('P-T', 'P-A', 'FR')
        counts = Counter(D.cluster_of(r) for rows in tasks.values() for r in rows)
        by_task = []
        for rows in tasks.values():
            costs = [cost.question_cost(reader, r['prompt_tokens'], r['timings']['new_tokens'],
                                        r['length_tokens'] if indexed else None, embedder, counts[D.cluster_of(r)])
                     for r in rows]
            rec = {k: mean(c[k] for c in costs) for k in costs[0]}
            rec['ingest_tokens'] = mean(r['length_tokens'] / counts[D.cluster_of(r)] for r in rows) if indexed else 0
            rec['new_tokens'] = mean(r['timings']['new_tokens'] for r in rows)
            by_task.append(rec)
        result[key] = {k: mean(c[k] for c in by_task) for k in by_task[0]}
    return result


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = D.OUT / 'figures'
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True, layout='constrained')
    fig.suptitle('Where accuracy is lost at 128K | Qwen3-8B, 512-token pages', fontsize=16)
    for ax, (family, rec) in zip(axes.flat, s['decomposition'].items()):
        budgets = {int(k.split('-b')[1]): v for k, v in rec['budgets'].items() if k.startswith('p512-')}
        xs = sorted(budgets)
        ax.axhline(0, color='0.6', lw=0.8)
        ax.axvline(xs.index(rec['leff']), color='#59636d', ls='--', lw=1.4, label='Effective window')
        for metric, color, label, offset in [('selection_loss', '#006f82', 'Selection', -0.04),
                                             ('distraction_loss', '#bf4c16', 'Distraction', 0.04)]:
            data = [budgets[x][metric] for x in xs]
            xx = [i + offset for i in range(len(xs))]
            ax.plot(xx, [100 * v['diff'] for v in data], 'o-', color=color, label=label, ms=5)
            ax.vlines(xx, [100 * v['lo'] for v in data], [100 * v['hi'] for v in data], color=color, lw=1.6)
        ax.set_xticks(range(len(xs)), [str(x // 1024) + 'K' for x in xs])
        ax.set_title(f"{family}   /   effective window {rec['leff']:,}", loc='left', fontsize=11)
        ax.grid(axis='y', alpha=0.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc='center left', frameon=False)
    fig.supxlabel('Page budget (tokens)   |   Bars show paired 95% cluster bootstrap intervals', fontsize=11)
    fig.supylabel('Accuracy difference (percentage points)', fontsize=11)
    fig.savefig(folder / 'decomposition.png', dpi=160)
    plt.close(fig)


def main():
    s = json.loads((D.OUT / 'summary.json').read_text(encoding='utf-8'))
    cfg = D.load_config()
    pool = D.Pool(cfg)
    out = audit(cfg, pool, s)
    out['cost'] = question_costs(cfg, pool, s)
    md = ['# D4 measurements', '', '## Cost per question', '',
          'Mean over tasks, with the mean over successful questions within each task. TFLOP = 10^12 operations.', '',
          '| Method and length | Prompt | Generated | Seconds | Reader TFLOP | Index tokens | Index TFLOP | Total TFLOP |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, v in out['cost'].items():
        c = s['cost'][key]
        md.append(f"| {key} | {c['prompt_tokens']:.0f} | {v['new_tokens']:.1f} | {c['seconds']:.2f} | "
                  f"{v['reader_flops']/1e12:.1f} | {v['ingest_tokens']:.0f} | {v['ingest_flops_per_question']/1e12:.1f} | "
                  f"{v['total_flops']/1e12:.1f} |")
    md += ['', '## Task accuracy with 95% cluster bootstrap intervals', '',
           '| Task | Method | Length | Scored | Skipped | Accuracy (%) |', '|---|---|---|---:|---:|---|']
    for task, methods in s['grid'].items():
        for method, lengths in methods.items():
            for length, v in lengths.items():
                md.append(f"| {task} | {method} | {length} | {v['n']} | {v['skipped']} | "
                          f"{100*v['accuracy']:.1f} [{100*v['lo']:.1f}, {100*v['hi']:.1f}] |")
    plot(s)
    D.atomic_write_json(D.OUT / 'audit.json', out)
    D.atomic_write_text(D.OUT / 'measurements.md', '\n'.join(md) + '\n')
    print(out['plans'])


if __name__ == '__main__':
    main()
