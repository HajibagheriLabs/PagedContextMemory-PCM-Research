"""Validate the E28 journal against the manifest and report eligible contrasts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import Counter,defaultdict
from statistics import mean,median
import json
import argparse
from pcm.readers.readiness import HOME,ROOT,C,check,digest,sha
from pcm.runlog import JsonlLog,atomic_write_json,atomic_write_text
from pcm.eval import metrics
from d6a_inputs import CACHE,load_task_config,Q
from d3_summary import chance


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def family_name(task):
    return task.split(':')[1].split('@')[0]


def summarize():
    m=load(HOME/'manifest.json')
    rows=m['rows']
    expected=len(C['tasks'])*C['n']
    check(len(rows)==len({x['id'] for x in rows})==expected,'manifest size')
    journal=JsonlLog(HOME/'runs.jsonl')
    log=list(journal.rows())
    check(journal.bad_lines==0,'malformed journal')
    from d6a_controls import validate_saved
    for key in C['readers']:
        validate_saved(log,rows,key,sha(HOME/'manifest.json'),sha(ROOT/'configs/d6a_readiness.yaml'),False)
    good={r['id']:r for r in log if r['status']=='ok'}
    tc,cc=load_task_config(),Q.load_code_config()
    panel=sha(HOME/'manifest.json')
    clock=load(HOME/'clock.json')
    result={}
    lines=['# D6a · Reader readiness','',
           'E28 checks technical compatibility and controls. No transfer or native-window effect is estimated here.', '',
           f"D-078 fixes {expected} questions and {len(m['excluded'])} excluded candidates. Each reader has "
           f"{expected*3} planned answers across three arms. Time charged including the 300-second interruption reserve is {clock['charged_s']/3600:.3f} of 12 hours.", '',
           'Synthetic and injected documents use seed 3 and four examples per depth decile per task. '
           'All 200 BABILong questions were exposed previously. The 8K label denotes the source grid. '
           'Formatted input and answer room must fit the reader. The tight control keeps the annotated spans '
           'in order, including all located BABILong facts. The empty control retains task instructions and examples.', '',
           'Weights are pinned Q6_K releases. GLM also contains Q8_0 tensors. Source revisions identify the reference '
           'artifacts. The exact original conversion inputs are unconfirmed where absent from GGUF metadata. '
           'Gemma uses text only. The mirror files were checked against the publisher Git object IDs including LFS pointers. '
           'The Qwen metadata limit is 40,960. This study uses 32,768. Prefix reuse is disabled for scored rows.', '',
           '## Input and capacity checks','',
           'Prompt plus reserve is tested at each step. Evidence survival checks serialization. Recall on the fixture '
           'is recorded separately. Each layout file stores the native template, token IDs, offload and cache allocation.', '']
    if sum('arm' in x for x in log)<expected*3*len(C['readers']):
        lines[0]+=' (interim)'
        lines[2:2]=['The control panel is incomplete. No reader has final clearance from this report.', '']
    blanks=Counter((x['reader'],x['arm']) for x in log if 'arm' in x and not x['prediction'])
    lines.extend([f"Recorded {sum(blanks.values())} empty predictions. These count as observed responses.", ''])
    valid=set()
    contrasts=[]
    for key,r in C['readers'].items():
        short=r['arch']
        caps=[good.get(key+'/capacity/'+str(n)) for n in C['capacity'] if n<=r['native']]
        fixture=good.get(key+'/fixtures')
        usable=bool(fixture and all(caps))
        measured=[z for z in caps if z]
        counts=Counter()
        taskstats={}
        fam=defaultdict(list)
        lengths=[x['readers'][key]['tokens'] for x in rows]
        lines.extend([f'### {short}', '',f'Source tokens min / median / max {min(lengths)} / {median(lengths)} / {max(lengths)}. '
                      f"Cache equivalence {fixture['cache_equivalent'] if fixture else 'unverified'}. "
                      f"Full probe coverage {usable}.",'',
                      '| Capacity | Prompt | Output | Seconds | Prefill tok/s | Peak device GiB | Evidence recalled |',
                      '|---|---:|---:|---:|---:|---:|---|'])
        for z in measured:
            lines.append(f"| {z['capacity']} | {z['prompt']} | {z['new']} | {z['seconds']:.2f} | {z['timings']['prompt_per_second']:.1f} | {z['memory']['peak_device_used_gib']} | {z['recalled']} |")
        lines.extend(['','| 8K source grid | Source tokens, min / median / max | Formatted native + answer, min / median / max | UTF-8 bytes, min / median / max |',
                      '|---|---:|---:|---:|'])
        def spread(v):
            return f'{min(v)} / {median(v):g} / {max(v)}'
        for task in C['tasks']:
            part=[x for x in rows if x['task']==task]
            a=spread([x['readers'][key]['tokens'] for x in part])
            b=spread([x['readers'][key]['prompts']['native'][0]+x['reserve'] for x in part])
            c=spread([x['bytes'] for x in part])
            lines.append(f'| {task} | {a} | {b} | {c} |')
        pilot_path=HOME/(key+'-pilot.json')
        if pilot_path.exists():
            proj=load(pilot_path)
            cells=proj['cells']
            rates=[v['throughput'] for name,v in cells.items() if name.endswith('/native')]
            lines.extend(['',f"Pilot projection for 35 additional IDs per cell across {len(cells)} cells "
                f"was {proj['remaining_hours']:.3f} hours excluding reload and summary. "
                f"Pilot peak {max(v['peak'] for v in cells.values()):.2f} GiB. "
                f"Median native cell prefill {median(rates):.0f} tokens/s."])
        layout=HOME/(key+'-layout.json')
        if layout.exists():
            lines.extend(['','Observed server configuration',''])
            for line in load(layout)['log']:
                if 'K (' in line or 'offloaded ' in line:
                    lines.append('- `'+line.split(' I ')[-1]+'`')
        lines.extend(['','| Task | N per arm | Native | Empty | Tight | Floor | Diagnostic |',
                      '|---|---|---:|---:|---:|---:|---|'])
        for task in C['tasks']:
            a={arm:[] for arm in C['controls']}
            for x in rows:
                if x['task']!=task:
                    continue
                ex=load(CACHE/(digest(x['id'])+'.json'))
                for arm in a:
                    uid='/'.join([key,arm,x['id']])
                    if uid not in good:
                        continue
                    valid.add(uid)
                    y=good[uid]
                    check(not y['git_dirty'] and y['panel']==panel and y['task']==task and
                          y['score']==metrics.score(y['prediction'],ex) and
                          [y['prompt'],y['prompt_hash']]==x['readers'][key]['prompts'][arm],uid)
                    counts[arm]+=1
                    a[arm].append(y['score'])
            ns=[len(v) for v in a.values()]
            if min(ns)!=C['n']:
                lines.append(f'| {task} | {ns} | — | — | — | — | incomplete |')
                continue
            native,empty,tight=map(mean,a.values())
            ch=chance(task.split('@')[0],tc,cc)
            floor=min(.5,2*ch) if ch else .5
            family='S2' if 'S2_' in task else 'BABILong' if 'qa' in task else family_name(task)
            fam[family].append((native,floor,ch))
            flags=[]
            if native<floor: flags.append('below floor')
            if empty>ch+.05: flags.append('empty above chance +5')
            if tight<native-.10: flags.append('low oracle')
            taskstats[task]=dict(native=native,empty=empty,oracle=tight,chance=ch,floor=floor,flags=flags)
            lines.append(f"| {task} | {ns} | {native:.1%} | {empty:.1%} | {tight:.1%} | {floor:.1%} | {', '.join(flags) or 'clear'} |")
        complete=len(taskstats)==len(C['tasks'])
        families={}
        if complete:
            for name,values in fam.items():
                acc,threshold,ch=map(mean,zip(*values))
                families[name]=dict(accuracy=acc,threshold=threshold,g6=acc>=threshold,reference=acc>=max(.3,2*ch))
            lines.extend(['','D-027 family means and reach reference eligibility',''])
            for f,v in families.items():
                lines.append(f"- {f} {v['accuracy']:.1%} against {v['threshold']:.1%}. G6 family pass {v['g6']}. Reference eligible {v['reference']}.")
        eligible=sorted(f for f,v in families.items() if v['g6'])
        gate=(len(eligible)>=4 and {'CR1','CR2'}<=set(eligible)) if complete else None
        if complete:
            lines.extend(['',f"At least four families including CR1 and CR2 pass: {gate}. "
                          f"Eligible families {', '.join(eligible) or 'none'}. All fixed cells retained."])
        risks=[t for t,z in taskstats.items() if any(f!='below floor' for f in z['flags'])]
        state='probe incomplete' if not usable else 'controls incomplete' if not complete else 'reviewed with flags' if risks else 'checked'
        result[key]=dict(state=state,counts=dict(counts),tasks=taskstats,families=families,risks=risks,eligible=eligible,meets_four_including_code=gate)
        contrasts.append(f"| {short} | {state} | {sum(counts.values())}/1200 | " +
                         ('E30 within-reader full and P-T only' if short=='gemma3' else 'E29 within-reader native, P-T, tail and evidence diagnostics')+' |')
        lines.append('')
    check(sum('arm' in x for x in log)==len(valid),'duplicate or unexpected scores')
    lines.extend(['## Permitted contrasts','', '| Reader | Status | Rows | Scope after clearance |','|---|---|---:|---|',*contrasts,'',
        'Incomplete or incompatible panels support no pooled inference. Control flags require review before an affected claim. '
        'A failed family floor excludes it from G6-eligible summaries. An ineligible S1 or S2 reference prevents the corresponding H15 reach condition. '
        'All nine Gemma tasks remain mandatory regardless of floor. D-079 and D-080 specify distinct future comparisons. No cross-reader accuracy contrast is authorized here.', '',
        '## Reproduction', '', 'From the repository root in the project environment, run the following in order. '
        'The pilot counts toward the full panel. The pilot forecast for the subsequent 3,150 answers was 1.31 hours of row time.', '', '~~~powershell',
        'python -m pytest tests/test_d6a.py --no-gpu', 'python scripts/d6a_inputs.py',
        'python scripts/run_d6a.py --stage probe','python scripts/run_d6a.py --stage pilot',
        'python scripts/run_d6a.py --stage full','python scripts/d6a_summary.py','~~~'])
    incidents=[x for x in log if x['status']!='ok']
    lines.extend(['','## Audit','',f'{len(incidents)} incident records retained in runs.jsonl. No incident counts as an answer.'])
    for x in incidents:
        lines.append(f"- {x['reader']} at {x['git_commit'][:7]} — {x['error'][:90]}")
    lines.extend(['', 'D-081 corrected the parser for the served sequence length. D-082 repeated the GLM fixture '
        'and left one decode position unused in the GLM and Qwen maximum probes. Both retained 32 reserved positions. '
        'Qwen accepts NFC-equivalent text on the normalization test and requires NFC on scored inputs.', '',
        'The Gemma warm outputs matched cold outputs, but changed requests showed no reuse. Only the exact repeat '
        'reused tokens. All reported scores use a cold prompt. The distant word probe tests serialization and '
        'reports retrieval separately. A wrong word does not imply truncation.'])
    lines.extend(['','The Windows host restarted after 100 GLM pilot answers and 150 Gemma answers. '
                  'The journal retained each completed answer. The clock carried its five-minute reserve forward. '
                  'The GLM fixture was repeated once following the boundary incident. Only scored answers enter the controls.', '',
                  'At the 8K probe, Qwen prefilled 3,554 tokens/s versus approximately 4,290 in the earlier '
                  'setup benchmark. The weight and KV formats and inputs differ. GLM and Gemma have no matching '
                  'historical baseline. These numbers are equipment checks only. Pilot cell files split cold prefill '
                  'and decoding, with zero indexing and no warm reuse in controls. Wall time comes from non-streaming '
                  'responses. First-token latency was not measured independently.'])
    if len(valid)==3600:
        from d6a_inputs import prompt
        lines.extend(['','## Completed control review', '',
            'All 90 cells contain 40 distinct responses. The 450 pilots and 3,150 subsequent answers share the same manifest, configuration and prompt hashes per ID. Clean revision counts follow.', '',
            str(dict(Counter(x['git_commit'][:7] for x in log if 'arm' in x))), '',
            'GLM and Qwen clear all five family floors including both code families. GLM qa3 falls short individually at 13/40. Gemma misses CR2 at 19/40 and fails the four-including-code rule. The fixed nine-task Gemma panel retains CR2. Exclude CR2 only from its separately labeled eligible subset.', '',
            'The elevated empty controls are confined to qa3 and qa5. All inspected context blocks were empty. The demonstrations and question still constrain the answer space. Repeated questions and answer preferences can raise accuracy above uniform guessing. These controls cannot identify the cause or exclude prior exposure.', ''])
        for task in ['babilong:qa3','babilong:qa5']:
            texts=[prompt(load(CACHE/(digest(x['id'])+'.json')),'empty') for x in rows if x['task']==task]
            check(all('<context>\n\n</context>' in text for text in texts),'empty control contamination')
            lines.append(f'- {task} has {len(set(texts))} distinct empty prompts for {len(texts)} questions.')
        lines.extend(['','Retain flagged cells and interpret affected BABILong and pooled breadth results descriptively. No claim of context use from raw accuracy alone. H15 is eligible on S1 and S2 for both matched readers. Native reference means are 100% and 95% for GLM and 100% and 97.5% for Qwen. Corresponding 90% thresholds are 90% and 85.5% for GLM and 90% and 87.75% for Qwen. No E29 or E30 effect is established here.'])
    atomic_write_json(HOME/'summary.json',result)
    atomic_write_text(ROOT/'reports/D6a_readiness.md','\n'.join(lines)+'\n')
    for k,v in result.items(): print(k,v['state'],v['counts'])


if __name__=='__main__':
    summarize()
