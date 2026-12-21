"""Rebuild D8 from validated E25 pairs. Costs include repeated prefixes."""
from collections import defaultdict
from statistics import mean

import numpy as np
from run_d4 import D, atomic_write_json, atomic_write_text
import run_d7 as d


def contrast(a, b, cfg):
    rng = np.random.default_rng(cfg['seed'])
    clusters = defaultdict(lambda: defaultdict(list))
    for r, base in zip(a, b, strict=True):
        assert r['example_id'] == base['example_id'] and r['task'] == base['task']
        clusters[r['task']][D.cluster_of_row(r)].append(r['score'] - base['score'])
    draws = np.zeros(cfg['bootstrap'])
    for docs in clusters.values():
        sums = np.array([sum(x) for x in docs.values()])
        sizes = np.array([len(x) for x in docs.values()])
        ix = rng.integers(len(docs), size=(len(draws),len(docs)))
        draws += sums[ix].sum(1)/sizes[ix].sum(1)*sizes.sum()/len(a)
    lo,hi = np.percentile(100*draws, [2.5,97.5])
    return dict(n=len(a), gain=100*mean(x['score']-y['score'] for x,y in zip(a,b)),
                lo=float(lo), hi=float(hi), clusters=sum(map(len,clusters.values())))


def costs(rows):
    ts = [t for r in rows for t in r['selection']['turns']]
    by_turn = []
    for i in sorted({t['turn'] for t in ts}):
        sub = [t for t in ts if t['turn'] == i]
        by_turn.append(dict(turn=i,n=len(sub),attempts=sum(t['attempt'] for t in sub),
                            lookups=sum(bool(t['lookup']) for t in sub),
                            prompt=sum(t['prompt'] for t in sub), output=sum(t['generation']['new_tokens'] for t in sub),
                            seconds=sum(t['seconds'] for t in sub)))
    return dict(n=len(rows), accuracy=100*mean(r['score'] for r in rows), turns=by_turn,
                lookups=sum(t['lookups'] for t in by_turn)/len(rows),
                prompt=mean(r['prompt_tokens'] for r in rows),
                output=mean(r['timings']['new_tokens'] for r in rows),
                seconds=mean(r['timings']['prepare_s']+r['timings']['total_s'] for r in rows))


def report(train, decision, test, cfg, home):
    valid_ids = set()
    stats, differences = {}, {}
    for split, panel in [('train', train), ('test',test)]:
        if not panel:
            continue
        for arm, rows in panel.items():
            grouped = defaultdict(list)
            for r in rows:
                grouped[r['task']+' '+r['length']].append(r)
                grouped['pooled' if split=='train' else 'pooled '+r['length']].append(r)
                valid_ids.add(r['id'])
            for name, group in grouped.items():
                label = f'{split} {name} {arm}'
                stats[label] = costs(group)
                if split=='test' and arm!='pt':
                    ids = {r['example_id'] for r in group}
                    differences[name] = contrast(group, [b for b in panel['pt'] if b['example_id'] in ids], cfg)
    if set(d.latest(cfg['experiment'])) != valid_ids:
        raise ValueError('unexpected journal rows')
    v = decision['winner']
    if test:
        primary = differences['pooled 128k']
        holds = primary['gain'] >= cfg['min_test_pp'] and primary['lo'] > 0
        verdict = 'H14-R supported.' if holds else 'H14-R unsupported.'
    else:
        assert not decision['proceed']
        verdict = 'Stopped on train. H14-R was not tested on held-out data.'
    lines = ['# D8 · Demand paging', '', verdict, '',
             'E25 uses Qwen3-8B Q8_0, f16 KV, greedy decoding and no prompt cache. P-T uses 512-token pages '
             'and a 16,384-token budget. P-D begins with identical pages. Each valid search re-ranks units '
             'by hybrid retrieval and adds up to 8,192 tokens in source order, subject to reader capacity. '
             'After two searches the reader must answer. Other replies are scored as given.', '',
             '## Training decision', '',
             'D-077 fixes ten cases each from qa2 at 128K, qa3 at 64K and CR2 a2 at 128K on train. '
             'The first five per cell are included pilots. Selection maximizes accuracy, breaking ties by '
             'valid fraction and then configuration order. Zero attempts counts as zero validity.', '']
    for arm, text in cfg['instructions'].items():
        s = decision['candidates'][arm]
        lines.extend([f"**{arm}** — {text}", '', f"Valid searches {s['valid']}/{s['attempts']} "
                      f"({s['rate']:.1%}). Paired change {s['gain']:+.2f} points.", ''])
    lines.extend([f"Selected **{v}**. Both 50% valid attempts and +2 points are required to continue. "
                  'The former token cap is retired under D-073. Only the pooled 128K gain of at least five points '
                  'with positive paired 95% lower bound decides H14-R. The 256K panel is diagnostic.', ''])
    if not test:
        lines.extend(['## Why training stopped', '',
                      'A request must occupy the entire reply as a single LOOKUP: line. A reply containing '
                      'the word LOOKUP with additional explanation counts as an attempt and is scored as an answer.', ''])
        ref = stats['train pooled pt']
        for arm in cfg['instructions']:
            rs = train[arm]
            z = stats['train pooled '+arm]
            wins = [r['task'] for r,b in zip(rs,train['pt']) if r['score'] > b['score']]
            losses = [r['task'] for r,b in zip(rs,train['pt']) if r['score'] < b['score']]
            searched = sum(len(r['selection']['turns']) > 1 for r in rs)
            malformed = [t for r in rs for t in r['selection']['turns'] if t['attempt'] and not t['lookup']]
            prose = sum('LOOKUP: ' in t['reply'] and len(t['reply'].strip().splitlines()) > 1 for t in malformed)
            lines.extend([f"**{arm}** gained {len(wins)} correct answers ({', '.join(wins) or 'none'}) "
                          f"and lost {len(losses)} ({', '.join(losses) or 'none'}). "
                          f"Searches ran on {searched} of {len(rs)} questions. Of {len(malformed)} malformed attempts, "
                          f"{prose} embedded a request in a longer response. Mean prompt ratio to P-T was "
                          f"{z['prompt']/ref['prompt']:.3f}×. " +
                          ('The observed change cannot be attributed to newly retrieved pages.' if not searched else
                           'This comparison includes both the instruction and the additional pages.'), ''])
        lines.extend(['These are tuning results on a small shared panel. They do not estimate held-out performance. '
                      'Pilot and remaining rows share identical inference code. Only the report generator and tests '
                      'changed between the two commits.', ''])
    if test:
        lines.extend(['## Held-out changes in accuracy', '',
                      'Paired percentile intervals use 10,000 document resamples within task, seed 0.', '',
                      '| Panel | N | Gain in points | 95% CI |','|---|---:|---:|---:|'])
        for label,x in differences.items():
            lines.append(f"| {label} | {x['n']} | {x['gain']:+.2f} | [{x['lo']:+.2f}, {x['hi']:+.2f}] |")
        lines.append('')
    lines.extend(['## Per question', '',
                  'Logical tokens count repeated prefixes. Seconds sum preparation and execution per question. '
                  'Preparation may overlap other questions. Index caches can warm across arms, so these are '
                  'descriptive service costs. No wall-clock speedup is inferred.', '',
                  '| Panel and arm | N | Accuracy | Lookups | Prompt | Output | Seconds |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for label,s in stats.items():
        lines.append(f"| {label} | {s['n']} | {s['accuracy']:.1f}% | {s['lookups']:.2f} | "
                     f"{s['prompt']:.1f} | {s['output']:.1f} | {s['seconds']:.3f} |")
    lines.extend(['','## Totals by turn', '',
                  'Seconds include selection and generation. Initial preparation is counted separately above. '
                  'Every reply, search, page list, prompt hash and generation timing is in results/E25_demand/runs.jsonl '
                  'under selection.turns. Only the terminal reply is scored.', '',
                  '| Panel and arm | Turn | N | Attempts | Valid | Prompt | Output | Seconds |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for label,s in stats.items():
        if 'pooled' in label:
            continue
        for t in s['turns']:
            lines.append(f"| {label} | {t['turn']} | {t['n']} | {t['attempts']} | {t['lookups']} | "
                         f"{t['prompt']} | {t['output']} | {t['seconds']:.3f} |")
    atomic_write_json(home/'summary.json', dict(decision=decision, costs=stats, paired=differences, verdict=verdict))
    atomic_write_text(home.parents[1]/'reports/D8_demand_paging.md', '\n'.join(lines)+'\n')
    print(verdict, len(valid_ids), 'verified answers')
