"""D4's rules (DEVIATIONS.md D-068, D-069): reworded code tasks, method configurations, the wording choice, L_eff, B*,
theta, E20's cells. CPU only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import d3_summary as D3  # noqa: E402
import d4_summary as D  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return D.load_config()


def _need(path: Path):
    if not path.exists():
        pytest.skip(f"{path} is not on this machine")


def test_reworded_examples_keep_documents_and_change_only_question_budget_and_id():
    from pcm.tasks.code.questions import load_examples

    _need(REPO_ROOT / "data" / "code" / "train" / "8k_s1000")
    base = load_examples("CR2", "8k", 3, 1000, split="train")
    for w, budget in (("a", 256), ("b", 256)):
        rew = load_examples(f"CR2@{w}", "8k", 3, 1000, split="train")
        for e0, e1 in zip(base, rew):
            assert e1["id"] == e0["id"].replace("-CR2-", f"-CR2@{w}-") and e1["id"] != e0["id"]
            assert e1["context"] == e0["context"] and e1["answers"] == e0["answers"]
            assert e1["evidence"] == e0["evidence"] and e1["scoring"] == e0["scoring"]
            assert e1["max_new_tokens"] == budget and e1["question"] != e0["question"]
            assert e0["params"]["name"] in e1["question"] and e0["params"]["path"] in e1["question"]
    with pytest.raises(ValueError):
        load_examples("CR2@z", "8k", 1, 1000, split="train")


def test_reworded_answers_are_read_from_the_last_line():
    from pcm.tasks.code.questions import score

    ex = {"scoring": "last_int", "answers": ["1741"]}
    assert score("get_x returns load_y() + 11; load_y returns 1730.\n1730 + 11 = 1741\nAnswer: 1741", ex) == 1.0
    assert score("1. test_digraph2\n2. test_graph\nAnswer: 2", {"scoring": "last_int", "answers": ["2"]}) == 1.0
    assert score("Answer: 11", ex) == 0.0


def test_d3_kinds_keep_d3_hashes(cfg):
    d3 = cfg["_d3"]
    for kind, ctx, task in (("native", "short", "code:CR1"), ("oracle", "long", "babilong:qa1"),
                            ("no_context", "short", "code:CR2@a")):
        assert D.method_hash(D.method_config(cfg, kind, task, ctx)) == D3.method_hash(D3.method_config(d3, kind, "8b-q8", ctx, task))


def test_d4_kinds_one_hash_per_setting(cfg):
    seen = {}
    for kind, p in (("pt", {"page": 512, "budget": 8192}), ("pt", {"page": 128, "budget": 8192}),
                    ("fr", {"page": 512, "budget": 8192}), ("pt", {"page": 512, "budget": 4096}),
                    ("pa", {"page": 512, "theta": 0.0, "max_budget": 16384}), ("m0", {})):
        for task in ("babilong:qa1", "code:CR1"):
            m = D.method_config(cfg, kind, task, **p)
            assert m["window"] == 32768 and m["backend"]["ctx_size"] == 32768
            h = D.method_hash(m)
            if kind == "m0":  # truncation has no text and code form
                continue
            assert h not in seen, (kind, p, task, seen.get(h))
            seen[h] = (kind, tuple(p.items()), task)
    assert D.method_hash(D.method_config(cfg, "m0", "code:CR1")) == D.method_hash(D.method_config(cfg, "m0", "synth:S1"))
    assert D.method_config(cfg, "pt", "code:CR2@a", page=512, budget=8192)["method"] == "pcm_code"
    assert D.method_config(cfg, "pt", "lcb:longcodeqa", page=512, budget=8192)["method"] == "pcm_code"
    pa = D.method_config(cfg, "pa", "synth:S1", page=512, theta=2.0, max_budget=8192)
    assert pa["selection"] == "adaptive" and pa["adaptive"] == {"theta": 2.0, "max_budget": 8192, "min_budget": 2048,
                                                                 "rerank_top": 64}


class _Pool(D.Pool):
    def __init__(self, cfg):
        super().__init__(cfg, names=[])

    def put(self, mcfg, task, length, split, scores, tokens=1000, seed=0):
        for i, s in enumerate(scores):
            eid = f"{task}-{length}-{split}-{i:04d}"
            self.cells[(D.method_hash(mcfg), task, length, split)][eid] = {
                "id": f"x:{eid}", "example_id": eid, "status": "ok", "score": float(s), "index": i, "seed": seed,
                "task": task, "length": length, "prompt_tokens": tokens, "timings": {"stop": "eos"}}


def test_wording_choice_rule(cfg):
    pool = _Pool(cfg)
    tr = cfg["wording"]["train"]
    n = tr["n"]
    acc = {"code:CR2": 2, "code:CR2@a2": 30, "code:CR2@b2": 30,      # tie between candidates: a
           "code:CR3": 10, "code:CR3@a2": 9, "code:CR3@b2": 10,      # no candidate above the old wording: none
           "code:CR4": 5, "code:CR4@a2": 6, "code:CR4@b2": 20}       # b better
    for t, k in acc.items():
        pool.put(D.method_config(cfg, tr["kind"], t, tr["ctx"]), t, tr["length"], "train", [1] * k + [0] * (n - k), seed=1000)
    ch = D.wording_choice(cfg, pool)
    assert ch["code:CR2"]["adopted"] == "code:CR2@a2"
    assert ch["code:CR3"]["adopted"] is None
    assert ch["code:CR4"]["adopted"] == "code:CR4@b2"
    tests = D.cells_wording_test(cfg, pool)
    assert {c["task"] for c in tests} == {"code:CR2@a2", "code:CR4@b2"}
    assert {(c["kind"], c["length"]) for c in tests} == {("native", "8k"), ("no_context", "128k"), ("oracle", "128k")}


def test_leff_rule():
    b = [2048, 4096, 8192, 16384, 24576]
    m3 = 0.80
    assert D.leff_rule({2048: .80, 4096: .75, 8192: .73, 16384: .70, 24576: .74}, m3, b, 0.9) == 8192  # 0.70 < 0.72 stops it
    assert D.leff_rule({2048: .60, 4096: .79, 8192: .79, 16384: .79, 24576: .79}, m3, b, 0.9) is None
    assert D.leff_rule({x: .8 for x in b}, m3, b, 0.9) == 24576
    assert D.leff_rule({2048: .72, 4096: .72, 8192: .5, 16384: .9, 24576: .9}, m3, b, 0.9) == 4096  # 0.72 = 0.9 x 0.8 holds


def test_bstar_tie_goes_to_the_smaller_budget(cfg):
    pool = _Pool(cfg)
    e = cfg["e19"]
    core = ["synth:S2_multikey", "babilong:qa1"]
    good = {8192: 40, 16384: 40}
    for t in core:
        for kind in ("pt", "fr"):
            for b in e["budgets"]:
                k = good.get(b, 30) if kind == "pt" else 40    # FR 0.80 >= 0.9 x oracle 0.84 at every budget
                pool.put(D.method_config(cfg, kind, t, page=e["page"], budget=b), t, e["length"], "test",
                         [1] * k + [0] * (e["n"] - k))
            for b in e["small_page"]["budgets"]:
                pool.put(D.method_config(cfg, kind, t, page=e["small_page"]["page"], budget=b), t, e["length"], "test",
                         [1] * 45 + [0] * (e["n"] - 45))
        pool.put(D.method_config(cfg, "oracle", t, "long"), t, e["length"], "test", [1] * 42 + [0] * 8)
    assert D.bstar(cfg, pool, core)["bstar"] == 8192          # 128-token pages (45/50) decide nothing
    le = D.leff(cfg, pool, core)
    assert le["reader"]["leff"] == 24576 and set(le["families"]) == {"S2", "BABILong"}


def test_theta_rule(cfg):
    pool = _Pool(cfg)
    t = cfg["tune"]
    core = ["synth:S2_multikey"]
    d = t["data"]["synth:S2_multikey"]
    n = t["n"]
    pool.put(D.method_config(cfg, "pt", core[0], page=512, budget=8192), core[0], d["length"], "train",
             [1] * 20 + [0] * (n - 20), tokens=8000, seed=1000)
    spec = {-4.0: (21, 9000), -2.0: (20, 7000), 0.0: (20, 5000), 2.0: (19, 3000), 4.0: (15, 2100)}
    for th, (k, tok) in spec.items():
        pool.put(D.method_config(cfg, "pa", core[0], page=512, theta=th, max_budget=16384), core[0], d["length"],
                 "train", [1] * k + [0] * (n - k), tokens=tok, seed=1000)
    ch = D.theta_choice(cfg, pool, core, 8192, 16384)
    # 1 point of tolerance on 30 examples: 19/30 is 3.3 points below 20/30, so theta 2 is out; 0 has the fewest tokens
    assert ch["theta"] == 0.0


def test_e20_cells_follow_lengths_and_n(cfg):
    pool = _Pool(cfg)
    tasks = ["synth:S1", "babilong:qa1", "babilong:qa6", "code:CR1", "code:CR4@a"]
    cells = D.cells_e20(cfg, pool, tasks, 8192, 0.0, 16384, external=False)
    have = {(c["kind"], c["task"], c["length"]): c["n"] for c in cells}
    assert ("pt", "babilong:qa6", "512k") not in have and ("pt", "babilong:qa6", "256k") in have
    assert have[("pt", "synth:S1", "256k")] == 300 and have[("pt", "code:CR1", "256k")] == 300
    assert have[("pt", "code:CR4@a", "256k")] == 100 and have[("pt", "babilong:qa1", "256k")] == 100
    assert have[("pt", "synth:S1", "1M")] == 50 and ("pa", "synth:S1", "1M") in have and ("fr", "synth:S1", "1M") not in have
    assert ("m0", "code:CR1", "128k") in have and ("oracle", "code:CR1", "256k") in have


def test_babilong_train_rows_stream(cfg):
    from pcm.tasks import babilong

    try:
        rows = babilong.load_train_rows("qa1", "4k", 3)
    except FileNotFoundError:
        pytest.skip("BABILong train set is not on this machine")
    assert len(rows) == 3 and all({"input", "question", "target"} <= set(r) for r in rows)


def test_derived_configs_copied_unchanged():
    """D-069 item 8: configs/pcm_text_8b.yaml and pcm_adaptive_8b.yaml are the run's derived files, unchanged."""
    for name in ("pcm_text_8b.yaml", "pcm_adaptive_8b.yaml"):
        run = REPO_ROOT / "results" / "E19_decomposition" / "configs" / name
        kept = REPO_ROOT / "configs" / name
        if not kept.exists():
            pytest.skip("the derived configurations are not in configs/ yet")
        assert run.read_text(encoding="utf-8") == kept.read_text(encoding="utf-8")


def test_every_d4_kind_is_a_registered_method(cfg):
    from pcm.eval.runner import METHODS

    for kind, p in (("pt", {"page": 512, "budget": 8192}), ("fr", {"page": 512, "budget": 8192}),
                    ("pa", {"page": 512, "theta": 0.0, "max_budget": 8192}), ("m0", {})):
        for task in ("synth:S1", "code:CR1"):
            assert D.method_config(cfg, kind, task, **p)["method"] in METHODS
    for kind, ctx in (("native", "short"), ("no_context", "short"), ("oracle", "long")):
        assert D.method_config(cfg, kind, "code:CR1", ctx)["method"] in METHODS


def test_family_curves_native_reference(cfg):
    task = next(iter(cfg['e20']['max_length']))
    cell = {'accuracy': 0.75}
    grid = {task: {'N0': {'8k': cell}, 'P-T': {'16k': cell, '512k': cell}}}
    curve = D.family_curves(cfg, grid, [task])[D.family_of(cfg, task)]
    assert curve == {'N0': {'8k': 0.75}, 'P-T': {'16k': 0.75}}
