"""Code suite data (specification, section 6.2): repositories, documents with CR1-CR4, checks. Resumable.

    python scripts/make_code_data.py --repos                 # pin, fetch, measure the candidates; choose by D-064
    python scripts/make_code_data.py --docs                  # test documents at every length (counts of section 6.2)
    python scripts/make_code_data.py --docs --split train    # train documents (train repositories only)
    python scripts/make_code_data.py --docs --lengths 8k 128k
    python scripts/make_code_data.py --verify                # rebuild a sample of every stored file and compare
    python scripts/make_code_data.py --external              # Qwen3 lengths of LongCodeQA, Code.Debug, Code.Run
    python scripts/make_code_data.py --sizes                 # bytes on disk

Archives go to data/repos/, documents to data/code/ (both git-ignored). What reports quote goes to
results/D2_code_suite/: repos_measure.jsonl (one line per candidate), repos_choice.json, docs_manifest.jsonl (one
line per document, no text), verify.json, external_lengths.json, sizes.json, make_code_data_env_history.jsonl.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pcm.env import collect_env  # noqa: E402
from pcm.runlog import JsonlLog, atomic_write_json, atomic_write_text  # noqa: E402
from pcm.tasks.common import get_tokenizer, repo_path  # noqa: E402

OUT = REPO_ROOT / "results" / "D2_code_suite"
CONFIG = REPO_ROOT / "configs" / "code_tasks.yaml"
_LOG = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG is not None:
        with _LOG.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- repositories
def repos(cfg: dict) -> None:
    from pcm.tasks.code import repos as R

    tok = get_tokenizer(cfg["tokenizer"])
    rc = cfg["repos"]
    root = repo_path(rc["dir"])
    meas = JsonlLog(OUT / "repos_measure.jsonl", id_field="repo")
    done = {r["repo"]: r for r in meas.rows()}
    for full in rc["candidates"]:
        if full in done:
            log(f"{full}: measured before ({done[full]['tag']}, {done[full]['usable_tokens']:,} tokens)")
            continue
        owner, name = full.split("/")
        t0 = time.perf_counter()
        pin = R.latest_release_tag(owner, name)
        meta = R.github_metadata(owner, name)
        url = R.archive_url(owner, name, pin["commit"])
        path = root / R.archive_name(owner, name, pin["commit"])
        log(f"{full}: {pin['tag']} {pin['commit'][:12]}, fetching {url}")
        sha = R.download(url, path, log=log)
        lic = R.license_of(path)
        m = R.measure(path, tok)
        rec = {"repo": full, **pin, "url": url, "archive": path.name, "archive_bytes": path.stat().st_size, "sha256": sha,
               "license_file": lic["file"], "license": lic["license"], **meta, **m,
               "measured_s": round(time.perf_counter() - t0, 1)}
        meas.append(rec)
        done[full] = rec
        log(f"{full}: {lic['license']}, {m['usable_files']:,} usable files, {m['usable_tokens']:,} tokens "
            f"({path.stat().st_size / 2**20:.0f} MiB archive)")
    for full in rc["candidates"]:  # the license is read again from each archive, with the current classifier
        lic = R.license_of(root / done[full]["archive"])
        done[full] = {**done[full], "license_file": lic["file"], "license": lic["license"]}
    choice = choose(cfg, [done[c] for c in rc["candidates"]])
    atomic_write_json(OUT / "repos_choice.json", choice)
    pinned = {"rule": "DEVIATIONS.md D-064", "tokenizer": cfg["tokenizer"], "repos": {}}
    for split in ("test", "train"):
        for full in choice[split]:
            r = done[full]
            pinned["repos"][full] = {"split": split, "tag": r["tag"], "commit": r["commit"], "url": r["url"],
                                     "archive": r["archive"], "sha256": r["sha256"], "bytes": r["archive_bytes"],
                                     "license": r["license"], "usable_files": r["usable_files"],
                                     "usable_tokens": r["usable_tokens"]}
    text = ("# Pinned code repositories (specification, section 6.2; rule 5.5.5). Written by scripts/make_code_data.py\n"
            "# --repos from results/D2_code_suite/repos_measure.jsonl by the rule of DEVIATIONS.md D-064.\n"
            "# Archives live in data/repos/ (git-ignored) and are never fetched at run time.\n")
    atomic_write_text(repo_path(rc["pinned"]), text + yaml.safe_dump(pinned, sort_keys=False, allow_unicode=True, width=120))
    log(f"chosen: test {choice['test']}; train {choice['train']}; left out {choice['left_out']}")


def choose(cfg: dict, measured: list[dict]) -> dict:
    """D-064: permissive license, at least min_usable_tokens, distinct projects, largest first; the n_test largest
    qualifying repositories are test, the next n_train train."""
    rule = cfg["repos"]["rule"]
    left_out, ok = {}, []
    for r in measured:
        if r["license"] not in rule["licenses"]:
            left_out[r["repo"]] = f"license {r['license']} (GitHub: {r.get('github_license')})"
        elif r["usable_tokens"] < rule["min_usable_tokens"]:
            left_out[r["repo"]] = f"{r['usable_tokens']:,} usable tokens < {rule['min_usable_tokens']:,}"
        else:
            ok.append(r)
    ok.sort(key=lambda r: (-r["usable_tokens"], r["repo"]))
    # n_test + n_train when enough qualify; otherwise train keeps its minimum and test takes the rest (largest first)
    n_train = max(rule["min_train"], min(rule["n_train"], len(ok) - rule["n_test"]))
    n_test = min(rule["n_test"], len(ok) - n_train)
    if n_test < rule["min_test"]:
        raise SystemExit(f"only {len(ok)} repositories qualify: fewer than {rule['min_test']} test and {rule['min_train']} train")
    test = [r["repo"] for r in ok[:n_test]]
    train = [r["repo"] for r in ok[n_test: n_test + n_train]]
    return {"qualifying": [r["repo"] for r in ok], "test": test, "train": train,
            "unused_qualifying": [r["repo"] for r in ok[n_test + n_train:]], "left_out": left_out,
            "tokens": {r["repo"]: r["usable_tokens"] for r in measured},
            "licenses": {r["repo"]: r["license"] for r in measured}}


# ---------------------------------------------------------------- documents
def pinned(cfg: dict) -> dict:
    return yaml.safe_load(repo_path(cfg["repos"]["pinned"]).read_text(encoding="utf-8"))["repos"]


def jobs_for(cfg: dict, split: str, lengths: list[str]) -> dict[str, list[tuple]]:
    """repo -> [(split, length, seed, index)]: document i of a cell comes from the split's repository i mod count
    (repositories in the order of configs/code_repos.yaml: largest first)."""
    d = cfg["documents"]
    repos_ = [r for r, e in pinned(cfg).items() if e["split"] == split]
    seed = d["test_seed"] if split == "test" else d["train_seed"]
    counts = d["n_test"] if split == "test" else d["n_train"]
    out: dict[str, list[tuple]] = {r: [] for r in repos_}
    for length in lengths:
        if length not in counts:
            continue
        for i in range(int(counts[length])):
            out[repos_[i % len(repos_)]].append((split, length, seed, i))
    return out


def _build_repo(args) -> dict:
    """Worker: every pending document of one repository."""
    import json

    from pcm.tasks.code.build import Repo, cache_dir_for
    from pcm.tasks.code.questions import GenerationError, doc_path, generate_document

    name, entry, jobs, cfg, log_file = args
    global _LOG
    _LOG = log_file
    pending = [j for j in jobs if not doc_path(j[0], j[1], j[2], j[3], cfg).is_file()]
    if not pending:
        return {"repo": name, "made": 0, "failed": []}
    tok = get_tokenizer(cfg["tokenizer"])
    t0 = time.perf_counter()
    repo = Repo(repo_path(cfg["repos"]["dir"]) / entry["archive"], tok, cfg["documents"]["header"], cache_dir_for(cfg),
                name=name, commit=entry["commit"])
    log(f"{name}: {len(repo.files):,} files, {repo.total_tokens:,} tokens in dependency order "
        f"({time.perf_counter() - t0:.0f} s); {len(pending)} documents to build")
    made, failed = 0, []
    for split, length, seed, i in pending:
        t = time.perf_counter()
        try:
            doc = generate_document(repo, split, length, seed, i, tok, cfg)
        except GenerationError as e:
            failed.append(str(e))
            log(f"FAILED {e}")
            continue
        atomic_write_text(doc_path(split, length, seed, i, cfg), json.dumps(doc, ensure_ascii=False))
        made += 1
        log(f"{doc['id']} ({name}): {doc['length_tokens']:,} tokens, {doc['n_files']} files, "
            f"{doc['attempts']} attempts, {time.perf_counter() - t:.1f} s")
    return {"repo": name, "made": made, "failed": failed}


def docs(cfg: dict, split: str, lengths: list[str], workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    jobs = jobs_for(cfg, split, lengths)
    entries = pinned(cfg)
    tasks = [(r, entries[r], j, cfg, _LOG) for r, j in jobs.items() if j]
    tasks.sort(key=lambda x: -x[1]["usable_tokens"])  # the largest repositories first: they take longest
    if workers <= 1:
        results = [_build_repo(x) for x in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_build_repo, tasks))
    failed = [f for r in results for f in r["failed"]]
    log(f"{split}: {sum(r['made'] for r in results)} documents built, {len(failed)} failed")
    manifest(cfg)
    if failed:
        raise SystemExit(f"{len(failed)} documents failed: {failed[:3]}")


def manifest(cfg: dict) -> None:
    """results/D2_code_suite/docs_manifest.jsonl, rebuilt from every stored document (no text)."""
    import json

    from pcm.tasks.code.questions import read_doc

    root = repo_path(cfg["documents"]["data_dir"])
    order = list(cfg["documents"]["lengths"])
    folders = [f for s in ("test", "train") for f in (root / s).glob("*_s*") if f.is_dir()]
    folders.sort(key=lambda f: (f.parent.name != "test", order.index(f.name.rsplit("_s", 1)[0])))
    lines = []
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            d = read_doc(path)
            q = {}
            for task, v in d["questions"].items():
                k = v["params"].get("k") if task in ("CR2", "CR3") else (v["params"]["n"] if task == "CR4" else 1)
                q[task] = {"answers": v["answers"], "depth_decile": v["depth_decile"], "k": k,
                           "evidence": [{f: e[f] for f in ("hop", "path", "tok_start", "tok_end", "decile")} for e in v["evidence"]]}
            rec = {f: d[f] for f in ("id", "split", "seed", "index", "length_name", "length_nominal", "length_tokens",
                                     "repo", "commit", "n_files", "start_file", "attempts")}
            rec.update({"bytes": path.stat().st_size, "questions": q})
            lines.append(json.dumps(rec, ensure_ascii=False))
    atomic_write_text(OUT / "docs_manifest.jsonl", "".join(x + "\n" for x in lines))
    log(f"manifest: {len(lines)} documents")


def verify(cfg: dict, indices: list[int]) -> None:
    """Rebuild documents `indices` (and the last one) of every stored cell with the current code; they must be
    identical to the stored ones."""
    import json

    from pcm.tasks.code.build import Repo, cache_dir_for
    from pcm.tasks.code.questions import generate_document, read_doc

    tok = get_tokenizer(cfg["tokenizer"])
    root = repo_path(cfg["documents"]["data_dir"])
    entries = pinned(cfg)
    wanted: dict[str, list[Path]] = {}
    for folder in sorted(p for s in ("test", "train") for p in (root / s).glob("*_s*") if p.is_dir()):
        have = sorted(folder.glob("*.json"))
        pick = sorted({min(i, len(have) - 1) for i in indices} | {len(have) - 1}) if have else []
        for i in pick:
            wanted.setdefault(read_doc(have[i])["repo"], []).append(have[i])
    checked, mismatched = 0, []
    for name, paths in wanted.items():
        e = entries[name]
        repo = Repo(repo_path(cfg["repos"]["dir"]) / e["archive"], tok, cfg["documents"]["header"], cache_dir_for(cfg),
                    name=name, commit=e["commit"])
        for path in paths:
            stored = read_doc(path)
            again = generate_document(repo, stored["split"], stored["length_name"], stored["seed"], stored["index"], tok, cfg)
            checked += 1
            if json.dumps(again, sort_keys=True, ensure_ascii=False) != json.dumps(stored, sort_keys=True, ensure_ascii=False):
                mismatched.append(stored["id"])
        log(f"verify {name}: {len(paths)} documents rebuilt")
    env = collect_env()
    atomic_write_json(OUT / "verify.json", {"code": {"git_commit": env["git_commit"], "git_dirty": env["git_dirty"]},
                                            "indices": indices, "checked": checked, "identical": checked - len(mismatched),
                                            "mismatched": mismatched})
    log(f"verify: {checked - len(mismatched)} of {checked} rebuilt documents identical to the stored ones")


def _dist(values: list[int]) -> dict:
    import numpy as np

    if not values:
        return {"n": 0}
    v = np.asarray(values)
    return {"n": int(v.size), "min": int(v.min()), "p10": int(np.percentile(v, 10)), "median": int(np.median(v)),
            "p90": int(np.percentile(v, 90)), "max": int(v.max())}


def external(cfg: dict) -> None:
    """Qwen3 lengths of LongCodeQA (per bucket) and of InfiniteBench Code.Debug and Code.Run, cached for the loaders."""
    from collections import Counter

    from pcm.tasks import infbench
    from pcm.tasks.code import lcb

    tok = get_tokenizer(cfg["tokenizer"])
    out: dict = {"longcodeqa": {}, "infbench": {}}
    budget = cfg["external"]["longcodeqa"]["max_new_tokens"]
    for bucket in cfg["external"]["longcodeqa"]["buckets"]:
        t0 = time.perf_counter()
        meta = lcb.ensure_meta(bucket, tok, cfg)
        rows = [meta[i] for i in sorted(meta)]
        out["longcodeqa"][bucket] = {
            "items": len(rows), "repositories": len({r["repo"] for r in rows}),
            "context_tokens": _dist([r["length_tokens"] for r in rows]), "prompt_tokens": _dist([r["prompt_tokens"] for r in rows]),
            "fit_32k_with_answer": sum(r["prompt_tokens"] + budget <= 32768 for r in rows),
            "largest_repository_share": round(max(Counter(r["repo"] for r in rows).values()) / len(rows), 3)}
        log(f"LongCodeQA {bucket}: {len(rows)} items ({time.perf_counter() - t0:.0f} s)")
    for task in infbench.CODE_TASKS:
        t0 = time.perf_counter()
        meta = infbench.ensure_meta(task, tok, None, log=log)
        rows = list(meta.values())
        out["infbench"][task] = {"rows": len(rows), "context_tokens": _dist([r["length_tokens"] for r in rows]),
                                 "prompt_tokens": _dist([r["prompt_tokens"] for r in rows])}
        log(f"InfiniteBench {task}: {len(rows)} rows ({time.perf_counter() - t0:.0f} s)")
    atomic_write_json(OUT / "external_lengths.json", out)


def sizes(cfg: dict) -> None:
    def tree(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    root = repo_path(cfg["documents"]["data_dir"])
    out = {"repos": {f.name: f.stat().st_size for f in sorted(repo_path(cfg["repos"]["dir"]).glob("*.zip"))},
           "documents": {f"{s}/{f.name}": tree(f) for s in ("test", "train") for f in sorted((root / s).glob("*_s*"))},
           "order_cache": tree(root / "cache"), "lcb_meta": tree(repo_path("data/meta/lcb"))}
    out["totals"] = {"repos": sum(out["repos"].values()), "documents": sum(out["documents"].values())}
    atomic_write_json(OUT / "sizes.json", out)
    log(f"sizes: archives {out['totals']['repos'] / 2**30:.2f} GiB, documents {out['totals']['documents'] / 2**30:.2f} GiB")


def main() -> int:
    global _LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", action="store_true")
    ap.add_argument("--docs", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--sizes", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="rebuild the manifest from the stored documents")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--lengths", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify-indices", nargs="*", type=int, default=[0, 9, 50, 99])
    args = ap.parse_args()
    cfg = load_config()
    (REPO_ROOT / "logs" / "D2").mkdir(parents=True, exist_ok=True)
    modes = [m for m in ("repos", "docs", "verify", "external", "sizes", "manifest") if getattr(args, m)]
    _LOG = REPO_ROOT / "logs" / "D2" / f"make_code_data_{'_'.join(modes) or 'none'}.log"
    env = collect_env()
    JsonlLog(OUT / "make_code_data_env_history.jsonl", id_field="timestamp_utc").append({**env, "argv": sys.argv[1:]})
    if env["git_dirty"]:
        log("warning: uncommitted code; the data will not be traceable to a commit")
    if args.repos:
        repos(cfg)
    if args.docs:
        docs(cfg, args.split, args.lengths or list(cfg["documents"]["lengths"]), args.workers)
    if args.manifest:
        manifest(cfg)
    if args.verify:
        verify(cfg, args.verify_indices)
    if args.external:
        external(cfg)
    if args.sizes:
        sizes(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
