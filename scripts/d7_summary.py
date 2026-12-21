"""D-076: audit selected pages, then evaluate H13 only on the complete answer panel."""
import argparse
from collections import defaultdict
from statistics import mean

import run_d7 as d


def label(task):
    return 'Code.Run' if task == d.PANELS[-1][0] else task.split(':')[1].split('@')[0]


def contrast(a, b):
    if not a or len(a) != len(b):
        raise ValueError('incomplete pairing')
    fields = ('example_id', 'task', 'length', 'question', 'answers', 'index')
    if len({r['example_id'] for r in a}) != len(a):
        raise ValueError('duplicate IDs')
    for x, y in zip(a, b):
        if any(x[k] != y[k] for k in fields):
            raise ValueError('pairing mismatch')
    x, y = ([float(r['score']) for r in rows] for rows in (a, b))
    clusters = [d.D.cluster_of_row(r) for r in a]
    res = d.D.M.paired_cluster_bootstrap(x, y, clusters, n_resamples=10000, seed=0, ci=.95)
    res.update(accuracy=mean(x), baseline=mean(y), wins=sum(i > j for i, j in zip(x, y)),
               losses=sum(i < j for i, j in zip(x, y)))
    return res


def holds(cr2, cr1):
    return cr2['diff'] >= .05 and cr2['lo'] > 0 and abs(cr1['diff']) <= .02


def movement(info, v):
    ref, arm = info['variants']['none'], info['variants'][v]
    gold = set(info['evidence_pages'])
    new = set(arm['pages']) - set(ref['pages'])
    lost = set(ref['pages']) - set(arm['pages'])
    return dict(added=len(new), evicted=len(lost), added_gold=len(new & gold),
                evicted_gold=len(lost & gold), changed=int(arm['prompt'] != ref['prompt']),
                expanded_tokens=arm['cost'], traversal_ms=1000 * arm['timings'].get('graph_s', 0))


def selection(screen):
    cells = {}
    for task, length in d.PANELS[:-1]:
        rows = [r for r in screen.values() if (r['task'], r['length']) == (task, length)]
        if len(rows) != d.N:
            raise ValueError((task, length, len(rows)))
        cell = cells[label(task) + ' ' + length] = {}
        for v in d.VARIANTS:
            hops = defaultdict(list)
            moves = []
            complete = []
            for r in rows:
                info = r['selection']
                arm = info['variants'][v]
                moves.append(movement(info, v))
                if [i for i, _ in arm['hops']] != [i for i, _ in info['variants']['none']['hops']]:
                    raise ValueError('evidence drift')
                for i, hit in arm['hops']:
                    hops[i].append(hit)
                complete.append(int(all(hit for _, hit in arm['hops'])))
            cell[v] = {k: mean(m[k] for m in moves) for k in moves[0]}
            cell[v].update(complete=mean(complete), hops={str(i): [sum(a), len(a)] for i, a in sorted(hops.items())})
    return cells


def screen_report(cells):
    lines = ['## Evidence selection without the reader', '',
             'Each cell has 100 questions. A hit requires the complete evidence token span. Counts are hits / items present. '
             'CR2 indices follow the definition chain from the named function. CR3 indices identify callers, not chain depth. '
             'All is the share of questions with every item kept. Changed compares exact prompt tokens with none.', '',
             '| Task | Variant | Hop 0 | Hop 1 | Hop 2 | Hop 3 | All | Changed |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for cell, data in cells.items():
        for v, a in data.items():
            counts = ['/'.join(map(str, a['hops'][str(i)])) if str(i) in a['hops'] else '—' for i in range(4)]
            lines.append(f"| {cell} | {v} | {' | '.join(counts)} | {a['complete']:.0%} | {a['changed']:.0%} |")
    lines.extend(['', '## Page additions and displacement', '',
                  'Means per question versus none. Evidence pages intersect at least one annotated span. '
                  'Subtract the evidence columns from the totals to obtain other pages. Expanded tokens include headers '
                  'and gaps. Traversal excludes graph loading, indexing and the common hybrid ranking.', '',
                  '| Task | Variant | Added | Evidence added | Evicted | Evidence evicted | Expanded tokens | Traversal ms |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for cell, data in cells.items():
        for v, a in data.items():
            values = ' | '.join(f'{a[k]:.2f}' for k in ('added', 'added_gold', 'evicted', 'evicted_gold',
                                                        'expanded_tokens', 'traversal_ms'))
            lines.append(f'| {cell} | {v} | {values} |')
    return lines


def costs(rows):
    def elapsed(part):
        return mean(d.io.seconds(r) for r in part) if part else None
    warm = [r for r in rows if not r.get('reused_from')]
    reused = [r for r in rows if r.get('reused_from')]
    return dict(tokens=mean(r['prompt_tokens'] for r in rows), warm_n=len(warm), warm_s=elapsed(warm),
                reused_n=len(reused), reused_s=elapsed(reused),
                generated_tokens=mean(r['timings']['new_tokens'] for r in rows),
                at_budget=mean(int(r['timings']['new_tokens'] >= r['_limit']) for r in rows))


def evaluate(screen):
    log = d.latest(d.ANSWERS)
    expected = set()
    grouped = defaultdict(lambda: defaultdict(list))
    table = {}
    cost = {}
    tc, _ = d.base.contexts({})
    for task, length in d.PANELS:
        name = label(task)
        panel = name + ' ' + length
        xs = d.examples(task, length, tc)
        ids = [x['id'] for x in xs]
        if ids != d.io.read(d.HOME / (task.split(':')[1] + '-' + length + '.json')):
            raise ValueError('ID manifest changed')
        by = {}
        cost[panel] = {}
        for v in d.VARIANTS:
            keys = d.ids(d.method(v), xs)
            expected.update(keys)
            if any(i not in log for i in keys):
                raise ValueError(('incomplete panel', v, panel))
            rows = [log[i] for i in keys]
            d.validate(rows, v, screen)
            for x, r in zip(xs, rows):
                if r['task'] != task or r['length'] != length or r['example_id'] != x['id']:
                    raise ValueError('wrong observation')
                if d.R.metrics.score(r['prediction'], x) != r['score']:
                    raise ValueError(('score changed', r['id']))
                r['_limit'] = x['max_new_tokens']
            by[v] = rows
            grouped[name][v].extend(rows)
            cost[panel][v] = costs(rows)
        table[panel] = {v: contrast(rows, by['none']) for v, rows in by.items()}
    if set(log) != expected or len(expected) != 4200:
        raise ValueError('unexpected answers')
    for name in ('CR1', 'CR2', 'CR3'):
        table[name] = {v: contrast(rows, grouped[name]['none']) for v, rows in grouped[name].items()}
    passes = {v: holds(table['CR2'][v], table['CR1'][v]) for v in d.VARIANTS[1:]}
    return dict(comparisons=table, cost=cost, passes=passes, supported=any(passes.values()))


def report(result):
    table = result['comparisons']
    winners = [v for v, passed in result['passes'].items() if passed]
    verdict = ('H13 supported by ' + ', '.join(winners) + '.' if winners else
               'H13 is unsupported. Pillar 2 failed on text and on code under the tested criteria.')
    lines = ['# D7 · Structure graphs on code', '', verdict, '',
             'E24 uses Qwen3-8B Q8_0 with f16 KV, 512-token nominal pages and the D4 budget of 16,384 tokens. '
             'The no-graph control ranks by embeddings and identifier BM25. Each variant uses the same token-counted '
             'page fill in document order. Graphs use at most three definition sites and 5% unit frequency, excluding '
             'builtins. Eight seeds start definition hops and PPR. Named callers enter immediately after the seeds.', '',
             'D-076 requires the same variant to gain at least five accuracy points on pooled CR2 with the lower '
             '95% bound above zero and stay within two points of the CR1 control. Both contrasts pool 100 questions '
             'at each length. All five tests use nominal paired percentile intervals, 10,000 draws by document within '
             'length, seed 0. Selecting any passing variant increases the chance of a false positive. CR2 uses a2. '
             'CR3 is diagnostic after its floor failure. Code.Run uses the fixed 100-example InfiniteBench subset at '
             'original lengths. Neither diagnostic decides H13. No variant was pruned.', '', '## Paired answers', '',
             '| Panel | Variant | N | Accuracy | Change in points [95% CI] | Wins / losses | H13 |',
             '|---|---|---:|---:|---:|---:|---|']
    for panel in ['CR2', 'CR1', 'CR3', 'Code.Run full'] + [label(t) + ' ' + l for t, l in d.PANELS[:-1]]:
        for v, a in table[panel].items():
            gate = ('Pass' if result['passes'][v] else 'Fail') if panel == 'CR2' and v != 'none' else '—'
            lines.append(f"| {panel} | {v} | {a['n']} | {a['accuracy']:.1%} | {100*a['diff']:+.2f} "
                         f"[{100*a['lo']:+.2f}, {100*a['hi']:+.2f}] | {a['wins']} / {a['losses']} | {gate} |")
    lines += [''] + screen_report(result['screen'])
    lines.extend(['', '## Costs per question', '',
                  'The runner reuses identical greedy prompts from E19, E20 and E24. Times are means of the larger of '
                  'preparation and execution per row. Reuse omits generation. Fresh rows may include cold indexing. '
                  'Times describe different subsets and do not estimate a paired speedup. A dash indicates no rows.', '',
                  '| Panel | Variant | Prompt tokens | Output tokens | At limit | Fresh N | Fresh s | Reused N | Reused s |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for panel, variants in result['cost'].items():
        for v, c in variants.items():
            fresh, reused = [('—' if x is None else f'{x:.3f}') for x in (c['warm_s'], c['reused_s'])]
            lines.append(f"| {panel} | {v} | {c['tokens']:.0f} | {c['generated_tokens']:.1f} | {c['at_budget']:.0%} "
                         f"| {c['warm_n']} | {fresh} | {c['reused_n']} | {reused} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--screen', action='store_true')
    args = parser.parse_args()
    screen = d.check_screen()
    cells = selection(screen)
    d.atomic_write_json(d.HOME / 'summary.json', cells)
    (d.HOME / 'recall.md').write_text('\n'.join(screen_report(cells)) + '\n', encoding='utf8')
    if args.screen:
        print('Verified 600 questions and 3600 selections')
        return
    result = evaluate(screen)
    result['screen'] = cells
    lines = report(result)
    d.atomic_write_json(d.RESULT / d.ANSWERS / 'summary.json', result)
    (d.ROOT / 'reports/D7_code_graph.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print('Verified 4200 answers', result['passes'])


if __name__ == '__main__':
    main()
