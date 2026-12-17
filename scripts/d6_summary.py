"""D-074 paired panels. Never substitute available cases for a fixed panel."""
from collections import defaultdict
from statistics import mean

import run_d6 as d


def paired(left, right, n):
    def index(rows):
        out = {(r['task'], r['length'], r['example_id']): r for r in rows}
        if len(rows) != n or len(out) != n or not n:
            raise ValueError('missing or duplicate pairs')
        if any(r['status'] != 'ok' or r['git_dirty'] or d.D.score_of(r) is None for r in rows):
            raise ValueError('invalid observation')
        return out

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError('panel mismatch')
    keys = sorted(a)
    for k in keys:
        if any(a[k][field] != b[k][field] for field in ('question', 'answers', 'index')):
            raise ValueError(('content mismatch', k))
    x, y = [[d.D.score_of(p[k]) for k in keys] for p in (a, b)]
    clusters = [d.D.cluster_of_row(a[k]) for k in keys]
    result = d.D.M.paired_cluster_bootstrap(x, y, clusters, n_resamples=10000, seed=0, ci=.95)
    result.update(left=mean(x), right=mean(y), right_over_left_tokens=(
        sum(r['prompt_tokens'] for r in right) / sum(r['prompt_tokens'] for r in left)))
    return result


def window(grid):
    last = None
    for b in d.GRID:
        if grid[b]['m3t'] <= 0 or grid[b]['fr'] < .9 * grid[b]['m3t']:
            break
        last = b
    return last


def compare(plan, journals, budgets, source, target):
    missing, ls, rs = [], [], []
    pt = {(c['task'], c['length']): c for c in d.cells(source, budgets[source])}
    expected = 0
    for c in plan:
        if c['reader'] != target:
            continue
        expected += c['n']
        p = pt[c['task'], c['length']]
        a = journals[p['exp']]
        b = journals[c['exp']]
        for i in c['ids']:
            x, y = a.get(p['hash'] + ':' + i), b.get(c['hash'] + ':' + i)
            if not x or not y or x['status'] != 'ok' or y['status'] != 'ok':
                missing.append([c['task'], c['length'], i])
                continue
            ls.append(x)
            rs.append(y)
    if missing:
        return dict(expected=expected, missing=missing, supported=None)
    pooled = paired(ls, rs, expected)
    lengths = {}
    for length in sorted({r['length'] for r in ls}):
        a, b = [[r for r in rows if r['length'] == length] for rows in (ls, rs)]
        lengths[length] = paired(a, b, len(a))
    return dict(pooled=pooled, lengths=lengths, supported=pooled['lo'] > -.05)


def ladder(reader, journals, d4, e19):
    data = defaultdict(list)
    if reader == '8b':
        for b in d.GRID:
            data['BABILong', 'pt', b] = [r for r in e19 if r['task'] in d.TEXT[2:] and
                                          r['method'] == f'pt-p512-b{b}-8b-q8-c32k']
    else:
        cfg = d.config(reader)
        for c in d.cells(reader):
            if c['kind'] != 'native':
                family = d.D.family_of(cfg, c['task'])
                rows = d.selected(c, journals[c['exp']])
                if len(rows) != c['n']:
                    raise ValueError(('incomplete screen', c['task']))
                d.validate(c, rows, False)
                data[family, c['kind'], c['budget']].extend(rows)
    out = {}
    for f in ('S2', 'BABILong', 'CR2'):
        grid = {}
        for b in d.GRID:
            if reader == '8b':
                grid[b] = d4['decomposition'][f]['budgets'][f'p512-b{b}']
            else:
                grid[b] = {label: mean(d.D.score_of(r) for r in data[f, kind, budget])
                           for label, kind, budget in [('pt', 'pt', b), ('fr', 'fr', b), ('m3t', 'oracle', None)]}
        last = window(grid)
        out[f] = dict(grid=grid, window=last)
        if f == 'BABILong' and last in d.GRID[:-1]:
            nxt = d.GRID[d.GRID.index(last) + 1]
            out[f]['change'] = paired(data[f, 'pt', nxt], data[f, 'pt', last], 250)
    return out


def curves(reader, budget, journals, plan):
    cfg = d.config(reader)
    tc, cc = d.base.contexts({})
    grid = {}
    floors = {}
    names = {'native': 'N0', 'pt': 'P-T', 'm1': 'M1', 'm1n': 'M1n'}
    panel = [c for c in d.cells(reader) if c['kind'] == 'native'] + list(d.cells(reader, budget))
    for c in panel + [c for c in plan if c['reader'] == reader]:
        rows = d.selected(c, journals[c['exp']])
        if len(rows) != c['n']:
            if 'ids' in c:
                continue
            raise ValueError(('incomplete curve', reader, c['task'], c['length']))
        d.validate(c, rows, False)
        task = c['task']
        acc = mean(d.D.score_of(r) for r in rows)
        if c['kind'] == 'native':
            threshold = d.D.D3.task_threshold(cfg['_d3'], d.D.base_task(task), tc, cc)
            floors[task] = dict(accuracy=acc, threshold=threshold, passed=acc >= threshold)
        grid.setdefault(task, {}).setdefault(names[c['kind']], {})[c['length']] = dict(
            accuracy=acc, prompt_tokens=mean(r['prompt_tokens'] for r in rows),
            seconds=mean(d.dense.seconds(r) for r in rows))
    out = dict(grid=grid, floors=floors, cost=d.D.cost_table(cfg, grid))
    if reader == '4b-2507':
        families = d.D.family_curves(cfg, grid, d.CORE)
        out['ecl'] = d.D.ecl_table(cfg, grid, families, d.CORE, tc, cc)
        for record in out['ecl'].values():
            record['eligible'] = all(floors[t]['passed'] for t in record['tasks'])
            threshold = max(.3, 2 * record['chance'], .9 * record['curve']['8k'])
            record['through_1M'] = record['eligible'] and all(
                record['curve'][l] >= threshold for l in cfg['e20']['lengths'])
    return out


def main():
    plan = d.dense.read(d.HOME / 'plan.json')
    projected = d.dense.read(d.HOME / 'dense_projection.json')
    if projected['plan'] != d.dense.digest(plan):
        raise ValueError('plan mismatch')
    optional = projected['hours']['14b-128k'] < 15
    eligible = [c for c in plan if optional or d.group(c) != '14b-128k']
    budgets = d.dense.read(d.HOME / 'budgets.json')
    journals = {exp: {r['id']: r for r in d.dense.journal(d.RESULT / exp)}
                for exp in ['E22_pair', 'E23_ladder']}
    if budgets != {r: d.choose(r, journals) for r in d.READERS}:
        raise ValueError('budget drift')
    d4 = d.dense.read(d.RESULT / 'D4_extension_8b/summary.json')
    e19 = d.dense.journal(d.RESULT / 'E19_decomposition')
    d5 = d.dense.read(d.RESULT / 'E21_dense_8b/summary.json')['comparisons']['pooled']
    panels = {r: curves(r, budgets[r], journals, plan) for r in d.READERS}
    order = ['1p7b', '4b', '8b', '14b']
    screens = {r: ladder(r, journals, d4, e19) for r in order + ['4b-2507']}
    windows = [[screens[r][f]['window'] or 0 for r in order] for f in ('S2', 'BABILong')]
    changes = [screens[r]['BABILong']['change'] for r in order if 'change' in screens[r]['BABILong']]
    h12 = {r: compare(eligible, journals, budgets, r, r) for r in order if r != '8b'}
    h12['8b'] = dict(pooled=d5, supported=d5['lo'] > -.05)
    budgets['8b'] = d4['derived']['bstar']['bstar']
    panels['8b'] = dict(cost=d4['cost'])
    result = dict(budgets=budgets, panels=panels, screens=screens, optional_14b=optional,
                  h9r=compare(plan, journals, budgets, '4b', '4b-2507'),
                  h10a=compare(plan, journals, budgets, '4b-2507', '4b-2507'),
                  h10b=sum(v['through_1M'] for v in panels['4b-2507']['ecl'].values()) >= 3,
                  h11a=all(w == sorted(w) for w in windows) and any(w[2] > w[0] for w in windows),
                  h11b=all(c['diff'] <= 0 for c in changes) and sum(c['hi'] < 0 for c in changes) >= 2,
                  h12=h12)
    d.atomic_write_json(d.HOME / 'summary.json', result)


    (d.ROOT / 'reports/D6_readers.md').write_text(report(result), encoding='utf8')


def report(result):
    """Render only after the full screens and extension curves pass validation."""
    order = ['1p7b', '4b', '8b', '14b']
    names = dict(zip(order + ['4b-2507'], ['1.7B', '4B', '8B', '14B', '4B Instruct 2507']))
    lines = ['# D6 reader study', '', '## H9-R and H10(a) — matched native comparisons', '',
             'D-074 fixes the panels. Differences are P-T minus dense in percentage points. '
             'Each interval uses 10,000 paired cluster bootstrap draws with seed 0. '
             'The lower 95% bound must exceed −5 points. Prompt token ratios are descriptive. '
             'The 128K screen overlaps evaluation. The 64K rows show sensitivity to that overlap.', '']

    def table(panels):
        lines.extend(['| Contrast | N | Difference [95% CI] | Dense / P-T tokens | Decision |',
                      '|---|---:|---:|---:|---|'])
        for label, rec in panels.items():
            if 'missing' in rec:
                counts = defaultdict(int)
                for task, length, _ in rec['missing']:
                    counts[task, length] += 1
                detail = ', '.join(f'{t} {l} ({n})' for (t, l), n in counts.items())
                lines.append(f'| {label} | — | Missing {detail} | — | Withheld |')
                continue
            for length, x in {'pooled': rec['pooled'], **rec.get('lengths', {})}.items():
                decision = ('Supported' if rec['supported'] else 'Not supported') if length == 'pooled' else '—'
                lines.append(f"| {label} {length} | {x['n']} | {100*x['diff']:+.2f} "
                             f"[{100*x['lo']:+.2f}, {100*x['hi']:+.2f}] | {x['right_over_left_tokens']:.2f} | {decision} |")
        lines.append('')

    table({'H9-R base 4B vs 2507': result['h9r'], 'H10(a) 2507 vs 2507': result['h10a']})
    verdict = lambda key: 'Supported' if result[key] else 'Not supported'
    lines.extend(['## H10(b) — stacking through 1M', '', verdict('h10b') + '. Three eligible families must '
                  'retain 90% of the 8K reference and meet both absolute floors at every length.', '',
                  '| Family | G6 | 8K | 16K | 32K | 64K | 128K | 256K | 512K | 1M | Through 1M |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    for f, rec in result['panels']['4b-2507']['ecl'].items():
        values = ' | '.join(f"{rec['curve'][l]:.1%}" for l in ['8k'] + d.config('4b')['e20']['lengths'])
        lines.append(f"| {f} | {rec['eligible']} | {values} | {rec['through_1M']} |")
    lines.extend(['', '## H11(a) and (b) — effective windows', '',
                  f"H11(a) — {verdict('h11a')}. H11(b) — {verdict('h11b')}. "
                  'The ladder excludes Instruct. D4 supplies the original 8B B* and the three common E19 budgets. '
                  'The last column measures the next BABILong P-T change in points. Censored windows have no next comparison.', '',
                  '| Reader | S2 L_eff | BABILong L_eff | CR2 L_eff | B* | Change [95% CI] |', '|---|---:|---:|---:|---:|---:|'])
    bars = []
    for r in names:
        s = result['screens'][r]
        wins = [s[f]['window'] for f in ('S2', 'BABILong', 'CR2')]
        values = ' | '.join('≥16384' if w == 16384 else str(w or '<4096') for w in wins)
        c = s['BABILong'].get('change')
        change = f"{100*c['diff']:+.2f} [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}]" if c else '—'
        b = result['budgets'][r]
        lines.append(f'| {names[r]} | {values} | {b} | {change} |')
        bars.append(f'{names[r]:<18}' + ' '.join(('█' * (w // 4096) if w else '<').ljust(5) for w in wins + [b]).rstrip())
    lines.extend(['', 'Figure 1. Each block spans 4,096 tokens. Four blocks mark the grid ceiling. '
                  'A less-than sign marks a window below the grid.', '', '```',
                  'Reader            S2    BABI  CR2   B*', *bars, '```', '', '## H12 — P-T minus M1 by size', '',
                  '1.7B uses the E16 text IDs with fresh llama.cpp BF16 answers on both sides. '
                  '8B retains D5. The 14B 128K CR2 a2 prompt needs 4.1x YaRN, above the 4x recipe. The panels differ by length and task, so the size trend is descriptive. '
                  + ('14B includes the 128K arm.' if result['optional_14b'] else 'The 14B 128K arm missed the pilot cutoff.'), ''])
    table({names[r]: result['h12'][r] for r in order})
    lines.extend(['## Cost per question', '', 'Means by method and nominal length. Reader FLOPs are estimates.', '',
                  '| Reader | Method and length | Prompt tokens | Seconds | Reader TFLOPs |', '|---|---|---:|---:|---:|'])
    for r in names:
        for label, v in result['panels'][r]['cost'].items():
            if label.split()[0] in ('P-T', 'N0', 'M1', 'M1n'):
                lines.append(f"| {names[r]} | {label} | {v['prompt_tokens']:.0f} | {v['seconds']:.2f} | {v['reader_flops']/1e12:.2f} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
