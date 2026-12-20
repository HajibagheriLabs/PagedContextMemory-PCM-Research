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
            # D-027 compares family means, while retaining individual flags.
            record['g6_floor'] = mean(floors[t]['threshold'] for t in record['tasks'])
            record['eligible'] = record['curve']['8k'] >= record['g6_floor']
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
    from pcm import cost as C
    cost = dict(d4['cost'])
    archive = d.dense.read(d.RESULT / 'E21_dense_8b/summary.json')
    for length, kv in [('64k', 'f16'), ('128k', 'q8_0')]:
        rows = [archive['cells'][f'{length} {t} {kv}'] for t in d.CORE]
        tokens = mean(r['prompt'] for r in rows)
        cost['M1 ' + length] = dict(prompt_tokens=tokens, seconds=mean(r['seconds'] for r in rows),
                                    reader_flops=C.forward_flops(C.reader_config('reader_8b'), int(tokens)))
    h12['8b']['lengths'] = {l: archive['comparisons'][l] for l in ('64k', '128k')}
    panels['8b'] = dict(cost=cost)
    result = dict(budgets=budgets, panels=panels, screens=screens, optional_14b=optional,
                  h9r=compare(plan, journals, budgets, '4b', '4b-2507'),
                  h10a=compare(plan, journals, budgets, '4b-2507', '4b-2507'),
                  h10b=sum(v['through_1M'] for v in panels['4b-2507']['ecl'].values()) >= 3,
                  h11a=all(w == sorted(w) for w in windows) and any(w[2] > w[0] for w in windows),
                  h11b=all(c['diff'] <= 0 for c in changes) and sum(c['hi'] < 0 for c in changes) >= 2,
                  h12=h12)
    d.atomic_write_json(d.HOME / 'summary.json', result)


    (d.ROOT / 'reports/D6_readers.md').write_text(report(result), encoding='utf8')


FINDINGS = """## Findings

Both 4B readers met the pooled noninferiority criterion against native Qwen3-4B-Instruct-2507. On the same 720 questions, base PCM-T scored 65.83%, Instruct PCM-T 65.14% and native Instruct 65.28%. Each PCM-T arm used about 82.7% fewer prompt tokens. Both pooled intervals include zero. Neither 64K-only interval clears the margin, so the pooled result does not establish noninferiority at each length.

At 1M, Instruct retained useful accuracy on multi-key and multi-value retrieval (S2) and CR1. CR2 fell from 95% at 8K to 4% at 1M. The evidence supports task-specific extension. The broad three-family criterion failed.

## Scope and coverage

E22 contributed 17,220 unique rows and E23 contributed 9,035. All latest records succeeded. D-075 retains the failed connection attempt in the journal. Recorded active time was 49.70 hours including pilots and recovery. Native Instruct used 12.44 of 25 hours. The optional 14B 128K dense projection was 15.0295 hours, above the strict 15-hour cutoff. Its nine five-example pilots are excluded from inference about accuracy. All 1,540 eligible new dense pairs matched. D4 and D5 supply the frozen 8B results.

Each core panel contains two S2 tasks, BABILong qa1–5 and CR1 and CR2 a2. Native 8K floors and both 4B PCM-T curves through 256K use 100 examples per task. Instruct uses 50 at 512K and 1M. The 14B curve uses 30 at 64K and 100 at 128K and 256K. At 256K the nine-task means were 58.00% (base 4B), 60.00% (Instruct) and 63.11% (14B). Dense comparisons use only matched IDs. Code questions sharing a document and length form one bootstrap cluster.

PCM-T selects 512-token pages. B* maximizes mean accuracy over the 128K screen of 50 examples per task excluding CR1, with ties favoring smaller budgets. L_eff is the last consecutive budget where forced recall retained at least 90% of tight-oracle accuracy. The budget grid is 4,096, 8,192 and 16,384. These are reader budgets, distinct from source lengths. The screen overlaps the 128K comparisons, including the entire 1.7B text panel."""


INTERPRETATION = """## Interpretation

**H10(b).** D-027 compares family means. QA3 missed its individual 33.34% floor on base 4B (32%), Instruct (28%) and 14B (31%). Instruct BABILong still cleared the family floor of 32.388%. At 32K, BABILong reached 53.0% against a 53.46% retention target, and CR2 reached 71% against 85.5%. Both fail there even though BABILong remains above the absolute floor. No task was dropped from a pooled comparison.

**H11.** The observed S2 and BABILong windows were nondecreasing across the base ladder, with strict gains from 1.7B to 8B. The ceiling prevents distinguishing larger true windows. Only 1.7B and base 4B had a next BABILong budget. Moving from 8,192 to 16,384 helped base 4B by 5.60 points, contradicting the predicted decline. Neither reader had an interval wholly below zero. H11(c)-R remains the D4 result.

**H12 is not supported across all four sizes.** The largest observed PCM-T advantage came on the 1.7B text-only panel. The middle effects were similar, then the 14B lower bound missed the margin by 0.49 points. This leaves 14B inconclusive. Different lengths, task mixes, weights (1.7B BF16, 4B Q8_0 and 14B Q4_K_M) and budget selection prevent a causal scaling claim. Both 4B variants use Q8_0 weights. The 64K dense runs use f16 KV. At 128K the 1.7B dense run uses f16 KV and native Instruct uses q8_0.

Costs below average each measured panel, so the PCM-T and dense sample counts can differ. Seconds reflect recorded row timings and exclude unrecorded setup. Reader FLOPs exclude document indexing. The token ratio in each comparison uses only matched questions."""


def report(result):
    """Render only after the full screens and extension curves pass validation."""
    # The interpretation is specific to the reviewed D6 results.
    import hashlib
    import json
    payload = json.dumps(json.loads(json.dumps(result)), sort_keys=True).encode()
    if hashlib.sha256(payload).hexdigest() != 'b2865e8bcde1015919c0420a1a3d7108bf8a8c6fadc86c0c124013ad50785dc4':
        raise ValueError('Results changed. Review the D6 interpretation before publication.')
    order = ['1p7b', '4b', '8b', '14b']
    names = dict(zip(order + ['4b-2507'], ['1.7B', '4B', '8B', '14B', '4B Instruct 2507']))
    lines = ['# D6 reader study', '', FINDINGS, '', '## H9-R and H10(a) — matched native comparisons', '',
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
    lines.extend([INTERPRETATION, '', '## Cost per question', '', 'Means by method and nominal length. Reader FLOPs are estimates.', '',
                  '| Reader | Method and length | Prompt tokens | Seconds | Reader TFLOPs |', '|---|---|---:|---:|---:|'])
    for r in names:
        for label, v in result['panels'][r]['cost'].items():
            if label.split()[0] in ('P-T', 'N0', 'M1', 'M1n'):
                lines.append(f"| {names[r]} | {label} | {v['prompt_tokens']:.0f} | {v['seconds']:.2f} | {v['reader_flops']/1e12:.2f} |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
