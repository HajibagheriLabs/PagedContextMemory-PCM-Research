"""E25. Greedy reader-driven expansion with no answer reuse."""
import re
from time import perf_counter

import numpy as np

from pcm.eval import runner as R
from pcm.index import select as S


def parse(text):
    s = text.strip()
    attempted = bool(re.search(r'\blookup\b', s, re.I))
    if len(s.splitlines()) == 1 and s.startswith('LOOKUP: '):
        q = s[8:].strip()
        if re.search(r'\w', q) and not (q.startswith('<') and q.endswith('>')):
            return True, q
    return attempted, None


def extend(pages, ranked, units_for, cost, ceiling):
    pages = set(pages)
    kept = {int(u) for p in pages for u in units_for(p)}
    for p in map(int, ranked):
        if p in pages:
            continue
        trial = kept.union(map(int, units_for(p)))
        if trial != kept and cost(sorted(trial)) <= ceiling:
            pages.add(p)
            kept = trial
    return sorted(pages), sorted(kept)


class Demand:
    reuses_answers = False

    def prepare(self, example, prompt):
        from pcm.models import chat_segments, encode_text

        p = super().prepare(example, prompt)
        if self.config['instruction']:
            for key in ('instruction', 'final'):
                after = prompt[2] + '\n\n' + self.config[key]
                chat = chat_segments(self.prep_tokenizer, *prompt[:2], after, example['context'])
                p[key] = encode_text(self.prep_tokenizer, chat.suffix)
        return p

    def ranked(self, p, query):
        from pcm.index.bm25 import BM25
        from pcm.index.code_units import code_terms

        b = self.config['bm25']
        if self.code:
            scores = BM25([code_terms(t) for t in p['texts']], **b).scores(code_terms(query))
        else:
            scores = BM25.from_texts(p['texts'], **b).scores(query)
        emb = p['emb']
        if emb is None:
            emb = self.cache.load(p['doc'], p['units'].bounds)
        cos = emb @ self.embedder.encode_query(query)
        order = S.order_by_score(S.rrf([cos, scores], self.config['rrf_k']))
        return self.page_rank(order, p['units'])

    def execute(self, p):
        import torch

        ex, units = p['example'], p['units']
        start = perf_counter()
        choice = self.select(p)
        pages = sorted(map(int, choice['kept_pages']))
        kept = sorted(map(int, choice['kept']))
        limit = self.config['max_lookups'] if self.config['instruction'] else 0
        turns = []
        query = None
        for i in range(limit + 1):
            suffix = p['instruction' if i < limit else 'final'] if limit else p['suffix']
            room = self.window_room(p['prefix'], suffix, self.max_new(ex))
            if i:
                cap = min(room, turns[-1]['body'] + self.budget // 2)
                cost = self.cost_fn(p)
                if not self.code:
                    def cost(xs):
                        return int(units.sizes[xs].sum()) + (len(S.spans_of(xs, units.bounds)) - 1) * len(self.gap_ids)
                pages, kept = extend(pages, self.ranked(p, query), self.units_of_page_fn(units), cost, cap)
            spans = S.spans_of(kept, units.bounds)
            body, gaps = self.expand(p, spans, kept)
            if len(body) > room or (i and len(body) > cap):
                raise ValueError('expansion over budget')
            ids = torch.cat([p['prefix'], body, suffix])
            self.sync()
            ready = perf_counter()
            text, gen = self._generate(ex, ids)
            end = perf_counter()
            attempt, query = parse(text) if i < limit else (False, None)
            turns.append(dict(turn=i+1, pages=pages, body=len(body), gaps=int(gaps),
                              prompt=len(ids), reply=text, attempt=attempt, lookup=query,
                              selection_s=ready-start, seconds=end-start, generation=gen,
                              **self.ids_shas(ex, ids)))
            if query is None:
                break
            start = end
        timings = dict(choice['timings'], new_tokens=sum(t['generation']['new_tokens'] for t in turns),
                       prompt_tok_per_s=turns[0]['generation']['prompt_tok_per_s'])
        return dict(prediction=text, prompt_tokens=sum(t['prompt'] for t in turns), selected_pages=pages,
                    selected_spans=spans, timings=timings, selection=dict(turns=turns, initial=choice['extra']))


class DemandText(Demand, R.PCMText):
    code = False


class DemandCode(Demand, R.PCMCode):
    code = True
