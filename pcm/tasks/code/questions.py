"""Documents of the own code suite with their four questions (CR1-CR4), scorers and the loader.

generate_document builds one document: a run of the repository's dependency order (pcm/tasks/code/build.py), then the
four independent injections (pcm/tasks/code/inject.py), then checks; a failed check starts a new attempt (a new
injection stream; the length aim is corrected from the measured length). Checks:

- the context is within the length tolerance (the 32K cell also leaves room for prompt and answer in the window);
- every changed file parses;
- every injected name and value occurs exactly where intended (CR1 value once; CR2 first name once, later names
  three times: definition, call, import; CR3 helper 1 + 2k times; CR4 marker on exactly n lines, each directly
  above a `def`); the CR2 answer occurs nowhere in the text;
- the designated evidence item (CR1, CR2 hop 0, CR3 caller 0) lies in the decile index mod 10, by token position.

Evidence items are located in the final text by search (not carried over from the edits), in characters and in
tokens of the context tokenized on its own, with their hop index. One JSON file per document (data/code/<split>/<length>_s<seed>/
<index>.json) holds the context, the file list and the four questions; load_examples turns a document into one example
per task (the context is shared, and the document id is the cluster of rule 5.5.6).
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from pcm.tasks.code.inject import STOP_WORDS
from pcm.tasks.common import (char_span_to_tokens, depth_decile, repo_path, stable_int,
                              tokenize_with_offsets, tokenizer_tag)

TASKS = ("CR1", "CR2", "CR3", "CR4")


class GenerationError(RuntimeError):
    pass


def load_code_config(path: Path | None = None) -> dict:
    import yaml

    return yaml.safe_load(Path(path or repo_path("configs/code_tasks.yaml")).read_text(encoding="utf-8"))


def doc_id(split: str, length_name: str, seed: int, index: int) -> str:
    return f"code-{'' if split == 'test' else split + '-'}{length_name}-s{seed}-{index:04d}"


def example_id(task: str, split: str, length_name: str, seed: int, index: int) -> str:
    return f"code-{'' if split == 'test' else split + '-'}{task}-{length_name}-s{seed}-{index:04d}"


def split_task(task: str) -> tuple[str, str | None]:
    """'CR2' -> ('CR2', None); 'CR2@a' -> ('CR2', 'a'): wording 'a' of the task (configs/code_tasks.yaml, `wordings`;
    DEVIATIONS.md D-068). A reworded task keeps its documents, evidence, answers and scorer; its question text and
    answer budget are the wording's, and its example ids carry the wording, so its rows never meet the old ones."""
    base, sep, wording = task.partition("@")
    return base, (wording if sep else None)


def reword(example: dict, task: str, cfg: dict) -> dict:
    """The example of `task` (a base task or one of its wordings) built from the base task's example."""
    base, wording = split_task(task)
    if wording is None:
        return example
    w = cfg["tasks"][base]["wordings"][wording]
    out = dict(example)
    out.update({"task": task, "wording": wording,
                "id": example_id(task, example["split"], example["length_name"], example["seed"], example["index"]),
                "question": question_text(base, example["params"], cfg, w["question"]),
                "max_new_tokens": int(w.get("max_new_tokens", example["max_new_tokens"]))})
    return out


def data_dir(split: str, length_name: str, seed: int, cfg: dict | None = None) -> Path:
    """data/code/<split>/<length>_s<seed>/: one JSON file per document, <index>.json."""
    cfg = cfg or load_code_config()
    return repo_path(cfg["documents"]["data_dir"]) / split / f"{length_name}_s{seed}"


def doc_path(split: str, length_name: str, seed: int, index: int, cfg: dict | None = None) -> Path:
    return data_dir(split, length_name, seed, cfg) / f"{index:04d}.json"


def read_doc(path: Path) -> dict:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def length_bounds(target: int, cfg: dict) -> tuple[int, int]:
    d = cfg["documents"]
    lo, hi = math.ceil((1 - d["length_tolerance"]) * target), target
    if target <= d["native_window"] < target + d["prompt_reserve"]:
        hi = d["native_window"] - d["prompt_reserve"]
    if hi < lo:
        raise ValueError(f"prompt_reserve leaves no room within the tolerance of {target}")
    return lo, hi


def hops_for(index: int, choices: list[int], shift: int = 0) -> int:
    """k for the document: cycles through `choices` every 10 documents (each k meets every decile)."""
    return int(choices[(index // 10 + shift) % len(choices)])


# ---------------------------------------------------------------- locating evidence in the final text
def _line_span(text: str, pos: int) -> tuple[int, int]:
    a = text.rfind("\n", 0, pos) + 1
    b = text.find("\n", pos)
    return a, (len(text) if b < 0 else b)


def _def_before(text: str, lo: int, pos: int, name: str) -> int:
    """Start of the nearest line before `pos` (inside [lo, pos)) that defines `name`."""
    best = None
    for m in re.finditer(rf"^[ \t]*(?:async[ \t]+)?def[ \t]+{re.escape(name)}\b", text[lo:pos], re.M):
        best = lo + m.start()
    if best is None:
        raise GenerationError(f"no definition of {name} before the evidence")
    return best


def locate(task: str, params: dict, text: str, region: dict) -> tuple[list[dict], list[dict]]:
    """(evidence items, links) as character spans {text, role, hop, char_start, char_end, path}."""
    ev, links = [], []

    def item(a, b, hop, path, role="evidence"):
        return {"text": text[a:b], "role": role, "hop": hop, "char_start": a, "char_end": b, "path": path}

    if task == "CR1":
        r = region[params["path"]]
        hits = [m for m in re.finditer(rf"(?<![\w.]){params['value']}(?!\w|\.\d)", text)]
        if len(hits) != 1 or not r["text_start"] <= hits[0].start() < r["end"]:
            raise GenerationError("CR1 value is not where it was put")
        a = _def_before(text, r["text_start"], hits[0].start(), params["qualname"].split(".")[-1])
        ev.append(item(a, _line_span(text, hits[0].start())[1], 0, params["path"]))
    elif task == "CR2":
        for i, (name, path) in enumerate(zip(params["names"], params["files"])):
            r = region[path]
            m = list(re.finditer(rf"^def {re.escape(name)}\(\):\n    return [^\n]*", text[r["text_start"]:r["end"]], re.M))
            if len(m) != 1:
                raise GenerationError(f"CR2 definition {name} found {len(m)} times in {path}")
            ev.append(item(r["text_start"] + m[0].start(), r["text_start"] + m[0].end(), i, path))
            if i > 0:
                prev = region[params["files"][i - 1]]
                imp = list(re.finditer(rf"^from [\w.]+ import {re.escape(name)}$", text[prev["text_start"]:prev["end"]], re.M))
                if len(imp) != 1:
                    raise GenerationError(f"CR2 import of {name} found {len(imp)} times")
                links.append(item(prev["text_start"] + imp[0].start(), prev["text_start"] + imp[0].end(), i, params["files"][i - 1], "import"))
    elif task == "CR3":
        h = params["name"]
        r = region[params["path"]]
        d = list(re.finditer(rf"^def {re.escape(h)}\(\*args, \*\*kwargs\):\n    return None", text[r["text_start"]:r["end"]], re.M))
        if len(d) != 1:
            raise GenerationError("CR3 helper definition not found once")
        links.append(item(r["text_start"] + d[0].start(), r["text_start"] + d[0].end(), -1, params["path"], "definition"))
        for i, (name, path) in enumerate(zip(params["callers"], params["caller_files"])):
            r = region[path]
            calls = list(re.finditer(rf"^[ \t]*{re.escape(h)}\(\)$", text[r["text_start"]:r["end"]], re.M))
            if len(calls) != 1:
                raise GenerationError(f"CR3 call found {len(calls)} times in {path}")
            c = r["text_start"] + calls[0].start()
            a = _def_before(text, r["text_start"], c, name)
            ev.append(item(a, r["text_start"] + calls[0].end(), i, path))
            imp = list(re.finditer(rf"^from [\w.]+ import {re.escape(h)}$", text[r["text_start"]:r["end"]], re.M))
            if len(imp) != 1:
                raise GenerationError("CR3 import not found once")
            links.append(item(r["text_start"] + imp[0].start(), r["text_start"] + imp[0].end(), i, path, "import"))
    elif task == "CR4":
        marks = list(re.finditer(rf"^[ \t]*# {re.escape(params['marker'])}\n[ \t]*(?:async[ \t]+)?def [^\n]*", text, re.M))
        if len(marks) != params["n"]:
            raise GenerationError(f"CR4 marker found above {len(marks)} definitions, expected {params['n']}")
        for i, m in enumerate(marks):
            path = next(p for p, r in region.items() if r["text_start"] <= m.start() < r["end"])
            ev.append(item(m.start(), m.end(), i, path))
    return ev, links


# ---------------------------------------------------------------- one document
def generate_document(repo, split: str, length_name: str, seed: int, index: int, tokenizer, cfg: dict | None = None) -> dict:
    from pcm.tasks.code import inject as I
    from pcm.tasks.code.build import assemble

    cfg = cfg or load_code_config()
    d, tcfg = cfg["documents"], cfg["tasks"]
    if (split == "test") != (seed < d["seed_limit"]):
        raise ValueError(f"{split} seeds are {'below' if split == 'test' else 'at or above'} {d['seed_limit']}")
    target = int(d["lengths"][length_name])
    lo, hi = length_bounds(target, cfg)
    base = (split, length_name, seed, index)
    did = doc_id(*base)
    # start where at least twice the target remains when the repository allows it (room for the fill to skip files)
    latest = repo.latest_start(2 * hi)
    if latest < 0:
        latest = repo.latest_start(hi)
    if latest < 0:
        raise GenerationError(f"{did}: {repo.archive.name} holds fewer than {hi} tokens")
    rng_start = np.random.default_rng(stable_int(*base, "start"))
    start = int(rng_start.integers(0, latest + 1))
    decile = index % 10
    k2 = hops_for(index, tcfg["CR2"]["hops"])
    k3 = hops_for(index, tcfg["CR3"]["callers"], shift=1)
    aim = (lo + hi) // 2 - min(600, target // 20)
    width = max(24, int(0.004 * target))
    modules = {f.path: f.module for f in repo.files}
    problems: list[str] = []
    # Phase 0 is the procedure of D-064. Phase 1 runs only when every phase-0 attempt failed: its length adjustment may
    # also drop unedited files before the last edited one, with more steps (documents found in phase 0 are unchanged).
    n_att = int(d["max_attempts"])
    for phase, attempt in [(0, a) for a in range(n_att)] + [(1, a) for a in range(n_att)]:
        idx = repo.fill(start, aim - 4 * width, aim + width)  # close enough: adjust_run fits the length later
        if idx is None:
            problems.append(f"attempt {attempt}: the order ends before {aim} tokens from file {start}")
            start = int(rng_start.integers(0, latest + 1))
            continue
        files = [(repo.files[i].path, repo.files[i].text) for i in idx]
        doc = I.Doc(files, {p: modules[p] for p, _ in files}, {p: repo.unique_module[p] for p, _ in files}, d["header"],
                    tokens=[repo.files[i].tokens for i in idx])
        rng = np.random.default_rng(stable_int(*base, "inject", attempt) if phase == 0 else
                                    stable_int(*base, "inject-fallback", attempt))
        touched, words, ints = set(), set(), set()
        margin = 0.015
        res = {
            "CR1": I.inject_cr1(doc, rng, decile, margin, tcfg["CR1"]["value_digits"], touched, ints),
            "CR3": I.inject_cr3(doc, rng, decile, margin, k3, words, touched),
            "CR2": I.inject_cr2(doc, rng, decile, margin, k2, tcfg["CR2"]["last_constant"], tcfg["CR2"]["step_constant"], words, ints),
        }
        res["CR4"] = I.inject_cr4(doc, rng, tcfg["CR4"]["count"], words, touched)
        missing = [t for t, r in res.items() if r is None]
        if missing:  # these files offer no place: another run of the order
            problems.append(f"attempt {attempt}: no placement for {missing}")
            start = int(rng_start.integers(0, latest + 1))
            continue
        by_file: dict[str, list] = {}
        for r in res.values():
            for e in r["edits"]:
                by_file.setdefault(e.path, []).append(e)
        edited, bad = {}, []
        for p, t in files:
            if p in by_file:
                t2 = I.apply_edits(t, by_file[p])
                try:
                    import ast

                    ast.parse(t2)
                except SyntaxError as e:
                    bad.append(f"{p}: {e.msg} line {e.lineno}")
                edited[p] = t2
        if bad:
            problems.append(f"attempt {attempt}: changed files do not parse: {bad[:2]}")
            continue
        # Length: the injections stay; unedited files after the last edited one are removed, or files that follow
        # in the order are added, until the context is within [lo, hi].
        idx = list(idx)
        for _ in range(8 if phase == 0 else 24):
            new_files = [(repo.files[i].path, edited.get(repo.files[i].path, repo.files[i].text)) for i in idx]
            text, regions = assemble(new_files, d["header"])
            ids, starts, ends = tokenize_with_offsets(tokenizer, text)
            n = len(ids)
            if lo <= n <= hi:
                break
            idx = adjust_run(repo, idx, set(edited), n, lo, hi, anywhere=phase == 1)
            if idx is None:
                break
        if not lo <= n <= hi:
            problems.append(f"attempt {attempt}: length {n} outside [{lo}, {hi}]")
            aim += (lo + hi) // 2 - n
            continue
        region = {r["path"]: r for r in regions}
        check = uniqueness_problems(text, res)
        questions, wrong = {}, []
        if not check:
            try:
                for task in TASKS:
                    ev, links = locate(task, res[task]["params"], text, region)
                    for it in ev + links:
                        t0, t1 = char_span_to_tokens(starts, ends, it["char_start"], it["char_end"])
                        it.update({"tok_start": t0, "tok_end": t1, "depth": round(t0 / n, 6), "decile": depth_decile(t0, n)})
                    dd = None if task == "CR4" else decile
                    if dd is not None and ev[0]["decile"] != dd:
                        wrong.append(f"{task} evidence at decile {ev[0]['decile']}, wanted {dd}")
                    questions[task] = {"question": question_text(task, res[task]["params"], cfg), "answers": res[task]["answers"],
                                       "evidence": ev, "links": links, "depth_decile": dd,
                                       "params": {k: v for k, v in res[task]["params"].items()}}
            except GenerationError as e:
                wrong.append(str(e))
        if check or wrong:
            problems.append(f"attempt {attempt}: {'; '.join(check + wrong)}")
            continue
        out = {
            "id": did, "split": split, "seed": seed, "index": index, "length_name": length_name, "length_nominal": target,
            "length_tokens": n, "tokenizer": tokenizer_tag(tokenizer), "repo": repo.name, "commit": repo.commit,
            "archive": repo.archive.name, "start_file": start, "n_files": len(new_files),
            "files": [[r["path"], r["start"]] for r in regions], "questions": questions,
            "attempts": attempt + 1 + phase * n_att, "context": text,
        }
        if phase:
            out["fallback"] = True
        return out
    raise GenerationError(f"{did}: {problems[-3:]}")


def adjust_run(repo, idx: list[int], edited: set[str], n: int, lo: int, hi: int, anywhere: bool = False) -> list[int] | None:
    """One step towards [lo, hi], by whole unedited files at the end of the run (file tokens are those of the file's
    block alone, close to what it adds to the document). Too long: drop unedited files after the last edited one,
    from the end, each no larger than what is still in excess (the best single fit when none is). Too short: add the
    files that follow in the order, each no larger than what is still missing, scanning at most 2,000 files.
    None when no file can move the length."""
    mid = (lo + hi) // 2
    slack = max(1, (hi - lo) // 4)
    last_edit = max((k for k, i in enumerate(idx) if repo.files[i].path in edited), default=-1)
    if n > hi:
        tail = [k for k in range(len(idx)) if repo.files[idx[k]].path not in edited] if anywhere else \
            list(range(last_edit + 1, len(idx)))
        if not tail:
            return None
        excess, drop = n - mid, set()
        for k in reversed(tail):
            t = repo.files[idx[k]].tokens
            if t <= excess + slack:
                drop.add(k)
                excess -= t
                if excess <= slack:
                    break
        if not drop:
            drop = {min(tail, key=lambda k: (abs(repo.files[idx[k]].tokens - (n - mid)), k))}
        return [i for k, i in enumerate(idx) if k not in drop]
    missing, add = mid - n, []
    for i in range(idx[-1] + 1, min(len(repo.files), idx[-1] + 2000)):
        t = repo.files[i].tokens
        if t <= missing + slack:
            add.append(i)
            missing -= t
            if missing <= slack:
                break
    return idx + add if add else None


def uniqueness_problems(text: str, res: dict) -> list[str]:
    from pcm.tasks.code.inject import whole_number, word_count

    out = []
    v = res["CR1"]["params"]["value"]
    if len(whole_number(v).findall(text)) != 1:
        out.append(f"CR1 value {v} occurs {len(whole_number(v).findall(text))} times")
    p2 = res["CR2"]["params"]
    for i, name in enumerate(p2["names"]):
        want = 1 if i == 0 else 3
        if word_count(text, name) != want:
            out.append(f"CR2 name {name} occurs {word_count(text, name)} times, expected {want}")
    if whole_number(int(res["CR2"]["answers"][0])).search(text):
        out.append("CR2 answer occurs in the text")
    p3 = res["CR3"]["params"]
    if word_count(text, p3["name"]) != 1 + 2 * p3["k"]:
        out.append(f"CR3 helper occurs {word_count(text, p3['name'])} times, expected {1 + 2 * p3['k']}")
    for name in p3["callers"]:
        if len(re.findall(rf"^[ \t]*(?:async[ \t]+)?def[ \t]+{re.escape(name)}\b", text, re.M)) != 1:
            out.append(f"CR3 caller {name} is not defined exactly once")
    p4 = res["CR4"]["params"]
    if text.count(p4["marker"]) != p4["n"]:
        out.append(f"CR4 marker occurs {text.count(p4['marker'])} times, expected {p4['n']}")
    return out


def question_text(task: str, params: dict, cfg: dict, template: str | None = None) -> str:
    q = template or cfg["tasks"][task]["question"]
    if task == "CR1":
        return q.format(path=params["path"], param=params["param"], kind=params["kind"], qualname=params["qualname"])
    if task == "CR2":
        return q.format(path=params["path"], name=params["name"])
    if task == "CR3":
        return q.format(path=params["path"], name=params["name"])
    return q.format(marker=params["marker"])


# ---------------------------------------------------------------- examples, prompts, scorers
def examples_of(doc: dict, task: str, cfg: dict) -> dict:
    q = doc["questions"][task]
    t = cfg["tasks"][task]
    return {
        "id": example_id(task, doc["split"], doc["length_name"], doc["seed"], doc["index"]),
        "benchmark": "code", "task": task, "family": t["family"], "split": doc["split"], "seed": doc["seed"],
        "index": doc["index"], "doc_id": doc["id"], "cluster": doc["id"], "repo": doc["repo"],
        "length_name": doc["length_name"], "length_nominal": doc["length_nominal"], "length_tokens": doc["length_tokens"],
        "question": q["question"], "answers": q["answers"], "evidence": q["evidence"], "links": q["links"],
        "depth_decile": q["depth_decile"], "params": q["params"], "scoring": t["scoring"],
        "max_new_tokens": t["max_new_tokens"], "chance": t["chance"], "context": doc["context"],
    }


def load_examples(task: str, length_name: str, n: int | None, seed: int, cfg: dict | None = None, split: str = "test") -> list[dict]:
    cfg = cfg or load_code_config()
    base, wording = split_task(task)
    if base not in TASKS:
        raise ValueError(f"unknown code task {task!r}")
    if wording is not None and wording not in (cfg["tasks"][base].get("wordings") or {}):
        raise ValueError(f"unknown wording {wording!r} of {base} (configs/code_tasks.yaml)")
    folder = data_dir(split, length_name, seed, cfg)
    total = len(list(folder.glob("*.json"))) if folder.is_dir() else 0
    want = total if n is None else int(n)
    if total < want or not total:
        raise FileNotFoundError(f"{folder} holds {total} documents, {want or 'some'} needed: build them with "
                                f"scripts/make_code_data.py --docs")
    return [reword(examples_of(read_doc(doc_path(split, length_name, seed, i, cfg)), base, cfg), task, cfg)
            for i in range(want)]


def prompt_parts(example: dict, cfg: dict | None = None) -> tuple[str, str, str]:
    p = (cfg or load_code_config())["tasks"]["prompt"]
    return p["system"], p["before"], p["after"].format(question=example["question"])


_INT = re.compile(r"(?<![\w.])-?\d+(?!\w|\.\d)")


def last_int(prediction: str) -> int | None:
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", prediction or "")
    found = _INT.findall(text)
    return int(found[-1]) if found else None


@lru_cache(maxsize=8)
def _def_names(context_key: str, context: str) -> frozenset:
    return frozenset(re.findall(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)", context, re.M))


def predicted_names(prediction: str, example: dict) -> set[str]:
    """CR3: identifiers in the answer (last part of a dotted name) that name a function defined in the document,
    leaving out the helper itself and common English words."""
    defined = _def_names(example["doc_id"], example["context"])
    found = {m.split(".")[-1] for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", prediction or "")}
    return {w for w in found if w in defined and w.lower() not in STOP_WORDS and w != example["params"]["name"]}


def name_set_scores(prediction: str, example: dict) -> dict:
    pred, gold = predicted_names(prediction, example), set(example["answers"])
    hit = len(pred & gold)
    return {"exact": float(pred == gold), "recall": hit / len(gold) if gold else None,
            "precision": hit / len(pred) if pred else 0.0, "predicted": sorted(pred)}


def score(prediction: str, example: dict) -> float:
    rule = example["scoring"]
    if rule == "last_int":
        v = last_int(prediction)
        return float(v is not None and v == int(example["answers"][0]))
    if rule == "name_set":
        return name_set_scores(prediction, example)["exact"]
    raise ValueError(f"unknown code scoring rule {rule!r}")
