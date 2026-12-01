"""D3 (configs/d3_readers.yaml, scripts/run_d3.py, scripts/d3_summary.py): CPU tests, run before any D3 row.

Covers: weight variants resolve to their base reader with their own file; the E17 formats differ in nothing but the
weights; every D3 method name has one hash; every native cell fits its server context with its answer budget; the
no-context prompt holds the question and nothing of the document; the code tight oracle keeps every gold unit and its
neighbours with headers; clusters; the floor rule (D-027) and the gate readers on toy rows.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import d3_summary as D  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return D.load_config()


@pytest.fixture(scope="module")
def tcfg():
    from pcm.tasks.common import load_task_config

    return load_task_config()


@pytest.fixture(scope="module")
def ccfg():
    from pcm.tasks.code.questions import load_code_config

    return load_code_config()


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from pcm.readers import reader_entry

    t = AutoTokenizer.from_pretrained(reader_entry("reader_8b")["hf_dir_path"])
    t.model_max_length = 10**12
    return t


# ---------------------------------------------------------------- readers and methods
def test_variants_resolve_to_their_base(cfg):
    from pcm.readers import backend_identity, load_readers, reader_entry

    raw = load_readers()
    base = reader_entry("reader_8b")
    for key, v in raw["variants_8b"].items():
        e = reader_entry(key)
        assert e["base"] == "reader_8b" and e["key"] == key
        for f in ("hf_id", "hf_revision", "hf_dir_path", "native_window", "geometry", "yarn"):
            assert e[f] == base[f], (key, f)
        for f in ("sha256", "bytes", "quant"):
            assert e[f] == v[f], (key, f)
        assert e["gguf_path"] != base["gguf_path"]
        ident = backend_identity({"type": "llamacpp", "reader": key})
        assert ident["gguf_sha256"] == v["sha256"] and ident["quant"] == v["quant"]


def test_phase_d_hashes_unchanged_by_variant_support():
    """The E15 rows' method hashes are still produced by run_d1's configurations (reader_entry change is neutral)."""
    import run_d1

    from pcm.eval.runner import method_hash
    from pcm.runlog import JsonlLog

    path = REPO_ROOT / "results" / "E15_bridge" / "runs.jsonl"
    if not path.is_file():
        pytest.skip("no E15 rows on this machine")
    stored = {r["method_hash"] for r in JsonlLog(path).rows()}
    made = {method_hash(m) for m in run_d1.e15_methods(run_d1.load_config()).values()}
    assert made <= stored


def test_formats_differ_only_in_weights(cfg):
    e = cfg["e17"]
    for kind, task in (("native", "synth:S1"), ("pt", "babilong:qa1"), ("pt", "code:CR2")):
        ref = D.method_config(cfg, kind, e["reference"], "short", task)
        for fmt in [e["candidate"]] + e["stage2"]["readers"]:
            m = D.method_config(cfg, kind, fmt, "short", task)
            a, b = copy.deepcopy(ref), copy.deepcopy(m)
            for x in (a, b):
                x.pop("name"), x.pop("reader"), x["backend"].pop("reader")
            assert a == b
            assert D.method_hash(m) != D.method_hash(ref)


def test_one_hash_per_method_name(cfg):
    names: dict = {}
    for c in D.cells_e17(cfg, "stage1") + D.cells_e17(cfg, "stage2") + D.cells_e18(cfg):
        names.setdefault(c["mcfg"]["name"], set()).add(D.method_hash(c["mcfg"]))
        assert c["mcfg"]["window"] == c["mcfg"]["backend"]["ctx_size"] == cfg["contexts"][c["ctx"]]
    assert all(len(v) == 1 for v in names.values()), names


def test_e18_floors_reuse_e17_rows(cfg):
    """The 8B's 8K cells of E17 are not run again in E18: the same configuration, read from E17."""
    e18 = {(c["reader"], c["task"]) for c in D.cells_e18(cfg, "floors")}
    for t in D.tasks_of(cfg, "e17_native"):
        assert ("8b-q8", t) not in e18
        assert D.floor_cell_source(cfg, "8b-q8", t) == cfg["e17"]["exp"]
        e17 = [c for c in D.cells_e17(cfg, "stage1") if c["reader"] == "8b-q8" and c["task"] == t][0]
        assert D.method_hash(e17["mcfg"]) == D.method_hash(D.method_config(cfg, "native", "8b-q8", "short", t))
    assert D.floor_cell_source(cfg, "8b-q8", "synth:S4_count") == cfg["e18"]["exp"]


def test_native_cells_fit_their_context(cfg, tcfg, tok):
    """Largest prompt + answer budget of every native cell against its server context (skips only BABILong 32K)."""
    from pcm.eval import runner as R
    from pcm.models import chat_segments, encode_text

    seen = set()
    for c in D.cells_e17(cfg, "stage1") + D.cells_e18(cfg, "floors") + D.cells_e18(cfg, "curves"):
        if c["kind"] != "native" or (c["task"], c["length"]) in seen:
            continue
        seen.add((c["task"], c["length"]))
        over = 0
        for ex in R.load_examples(c["task"], c["length"], c["n"], 0, tcfg):
            system, before, after = R.prompt_for(ex, tcfg)
            chat = chat_segments(tok, system, before, after, "")
            budget = int(c["mcfg"]["max_new_tokens"].get(f"{ex.get('benchmark', 'synth')}:{ex['task']}", ex["max_new_tokens"]))
            n = len(encode_text(tok, chat.prefix)) + len(encode_text(tok, chat.suffix)) + int(ex["length_tokens"]) + budget
            over += n > c["mcfg"]["window"]
        if c["task"].startswith("babilong:") and c["length"] == "32k":
            assert over <= 10, (c["task"], over)   # Phase A: about 8 of 1,000 BABILong 32K prompts exceed 32,768
        else:
            assert over == 0, (c["task"], c["length"], over)


# ---------------------------------------------------------------- the new methods
def test_no_context_prompt_is_the_question_alone(tok):
    from pcm.eval import runner as R
    from pcm.tasks.code.questions import load_examples

    ex = load_examples("CR1", "128k", 1, 0)[0]
    m = R.NoContext({"method": "no_context", "name": "nc", "reader": "reader_8b", "window": 16384})
    m.prep_tokenizer = tok
    out = m.prepare(ex, R.prompt_for(ex))
    text = tok.decode(out["ids"])
    assert ex["question"] in text and "You are a helpful assistant." in text
    assert "<code>" not in text and "# ==== file:" not in text and "Below is the source code" not in text
    assert text.rstrip().endswith("<think>\n\n</think>".rstrip()) or "<think>\n\n</think>" in text
    assert len(out["ids"]) < 200 and out["spans"] == []


@pytest.mark.parametrize("task", ["CR1", "CR2", "CR3", "CR4"])
def test_code_tight_oracle_keeps_gold_and_neighbours(tok, task):
    from pcm.eval import runner as R
    from pcm.index import select as S
    from pcm.index.code_units import Expander
    from pcm.tasks.code.questions import load_examples

    m = R.CodeOracle({"method": "oracle_code", "name": "m3t-code", "reader": "reader_8b", "unit": 128, "snap": 32,
                      "page": 512, "pad_units": 1, "selection_only": True})
    m.tokenizer = m.prep_tokenizer = tok
    m.stops = [151643, 151645]
    m.unit, m.snap, m.budget, m.page, m.per_page = 128, 32, 28672, 512, 4
    m.gap_ids = None
    m.expander = Expander(tok)
    m.answer_cache = {}
    for ex in load_examples(task, "8k", 3, 0):
        prepared = m.prepare(ex, R.prompt_for(ex))
        out = m.execute(prepared)
        units = prepared["units"]
        gold = {u for it in S.evidence_units(ex["evidence"], units.bounds) for u in it}
        kept = set(S.unpack_units(out["selection"]["units_b64"], units.n_units).tolist())
        assert gold <= kept
        want = {v for u in gold for v in (u - 1, u, u + 1) if 0 <= v < units.n_units}
        assert kept == want
        assert out["selection"]["unit_recall"] == 1.0
        body = tok.decode(m.expand(prepared, out["selected_spans"], np.asarray(sorted(kept)))[0])
        for ev in ex["evidence"]:
            assert ev["text"] in body
        assert "# file: " in body


# ---------------------------------------------------------------- reading rules on toy rows
class ToyPool:
    def __init__(self):
        self.cells, self.by_id = {}, {}

    def add(self, mcfg, task, length, scores, preds=None, bench="synth"):
        h = D.method_hash(mcfg)
        rows = {}
        for i, s in enumerate(scores):
            ex = f"{task}-{length}-{i}"
            r = {"id": f"{h}:{ex}", "example_id": ex, "status": "ok", "score": float(s), "prediction": (preds or {}).get(i, "x"),
                 "task": task, "length": length, "index": i, "benchmark": bench, "timings": {"stop": "stop_id"}}
            rows[ex] = r
            self.by_id[r["id"]] = r
        self.cells[(h, task, length)] = rows

    def cell(self, mcfg, task, length):
        return self.cells.get((D.method_hash(mcfg), task, length), {})


def _stage1_pool(cfg, worse_by: int):
    p = ToyPool()
    e = cfg["e17"]
    rng = np.random.default_rng(0)
    for c in e["stage1"]["cells"]:
        for t in D.tasks_of(cfg, c["tasks"]):
            ref = (rng.random(cfg["n"]) < 0.7).astype(int)
            cand = ref.copy()
            flip = np.flatnonzero(cand == 1)[:worse_by]
            cand[flip] = 0
            p.add(D.method_config(cfg, c["kind"], e["reference"], c["ctx"], t), t, c["length"], ref,
                  bench="code" if t.startswith("code:") else "synth")
            p.add(D.method_config(cfg, c["kind"], e["candidate"], c["ctx"], t), t, c["length"], cand,
                  bench="code" if t.startswith("code:") else "synth")
    return p


def test_g5_reading(cfg):
    g = D.gate_g5(cfg, _stage1_pool(cfg, 0))
    assert g["read"] and g["passes"] and g["diff"] == 0.0
    g = D.gate_g5(cfg, _stage1_pool(cfg, 3))           # 3 of 100 lost in every cell: -3.0 points
    assert g["read"] and not g["passes"] and abs(g["diff"] + 0.03) < 1e-9 and not g["diff_ok"]
    assert not D.gate_g5(cfg, ToyPool())["read"]


def test_floor_rule_d027(cfg, tcfg, ccfg):
    assert D.task_threshold(cfg, "code:CR4", tcfg, ccfg) == pytest.approx(2 * 0.0909)
    assert D.task_threshold(cfg, "code:CR1", tcfg, ccfg) == 0.5
    assert D.task_threshold(cfg, "synth:S4_freq", tcfg, ccfg) == pytest.approx(0.4)
    assert D.task_threshold(cfg, "babilong:qa6", tcfg, ccfg) == 0.5
    p = ToyPool()
    f = cfg["e18"]["floors"]
    for t in D.tasks_of(cfg, "floors"):
        acc = {"code:CR1": 50, "code:CR2": 49, "code:CR4": 19}.get(t, 0)
        p.add(D.method_config(cfg, "native", "4b", f["ctx"], t), t, f["length"], [1] * acc + [0] * (100 - acc),
              bench="code" if t.startswith("code:") else "synth")
    fl = D.floors(cfg, p, "4b", tcfg, ccfg)
    assert fl["CR1"]["passes"] and not fl["CR2"]["passes"] and fl["CR4"]["passes"] and not fl["S1"]["passes"]
    assert fl["CR1"]["ecl_floor"] == pytest.approx(0.3)


def test_g6_g7_reading(cfg, tcfg, ccfg):
    p = ToyPool()
    f, v = cfg["e18"]["floors"], cfg["e18"]["validity"]
    acc8 = {"synth:S1": 100, "synth:S2_multikey": 90, "synth:S2_multivalue": 90, "babilong:qa1": 60, "babilong:qa2": 40,
            "babilong:qa3": 30, "babilong:qa4": 60, "babilong:qa5": 70, "code:CR1": 90, "code:CR2": 60, "code:CR3": 40,
            "code:CR4": 20}
    for t in D.tasks_of(cfg, "floors"):
        a = acc8.get(t, 10)
        p.add(D.method_config(cfg, "native", "8b-q8", f["ctx"], t), t, f["length"], [1] * a + [0] * (100 - a),
              bench="code" if t.startswith("code:") else "synth")
    g6 = D.gate_g6(cfg, p, tcfg, ccfg)
    assert g6["read"] and g6["passes"] and set(g6["passing"]) == {"S1", "S2", "BABILong", "CR1", "CR2", "CR4"}
    ctx = {c["kind"]: c["ctx"] for c in v["cells"] if c["tasks"] == "code"}
    for t, (nc, orc) in {"code:CR1": (0, 88), "code:CR2": (5, 55), "code:CR3": (0, 40), "code:CR4": (14, 30)}.items():
        p.add(D.method_config(cfg, "no_context", "8b-q8", ctx["no_context"], t), t, v["length"], [1] * nc + [0] * (100 - nc), bench="code")
        p.add(D.method_config(cfg, "oracle", "8b-q8", ctx["oracle"], t), t, v["length"], [1] * orc + [0] * (100 - orc), bench="code")
    g7 = D.gate_g7(cfg, p, tcfg, ccfg)
    assert g7["read"] and g7["passes"]
    p.add(D.method_config(cfg, "no_context", "8b-q8", ctx["no_context"], "code:CR2"), "code:CR2", v["length"], [1] * 6 + [0] * 94, bench="code")
    assert not D.gate_g7(cfg, p, tcfg, ccfg)["passes"]


def test_code_questions_of_one_document_share_a_cluster():
    a = {"benchmark": "code", "length": "8k", "index": 7, "task": "CR1", "example_id": "x"}
    b = {"benchmark": "code", "length": "8k", "index": 7, "task": "CR2", "example_id": "y"}
    c = {"benchmark": "code", "length": "128k", "index": 7, "task": "CR2", "example_id": "z"}
    s = {"benchmark": "synth", "length": "8k", "index": 7, "task": "synth:S1", "example_id": "s"}
    assert D.cluster_of(a) == D.cluster_of(b) != D.cluster_of(c) != D.cluster_of(s)
