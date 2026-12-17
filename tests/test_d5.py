"""D5 design, guards and simulated lifecycle. No inference."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_d5 as d
import d5_summary as s


def test_grid():
    cfg = d.config()
    cells = d.grid(cfg)
    assert len(cells) == len(set(cells)) == 25
    assert sum(fixed for _, _, _, fixed in cells) == 9
    assert [sum(40 if fixed else n for _, _, _, fixed in cells) for n in cfg["candidates"]] == [1000, 920, 840]
    assert "code:CR3" not in cfg["core"] and "code:CR2@a2" in cfg["core"]


def test_recipe():
    c = d.config()
    assert d.method(c, 65536, "f16", False)["backend"]["yarn_factor"] == 2
    for kv in ("f16", "q8_0", "q4_0"):
        m = d.method(c, 131844, kv, True)
        b = m["backend"]
        assert b["yarn_factor"] == 4.1 and b["ctx_size"] == 132096
        assert b["cache_prompt"] and b["cache_type_k"] == b["cache_type_v"] == kv
        assert b["seed"] == 0 and m["block"] == 2048


def test_h8_boundaries_and_pairing():
    cfg = d.config()
    assert s.passed(cfg, -0.049, 10)
    assert not s.passed(cfg, -0.05, 10)
    assert not s.passed(cfg, 0.2, 9.999)
    assert s.ratio([(10, 2), (20, 1)]) == 10
    with pytest.raises(ValueError, match="unpaired"):
        s.compare(cfg, [({"example_id": "x"}, {"example_id": "y"})])
    a = dict(example_id="x", score=1, prompt_tokens=10, benchmark="code", index=1, length="64k")
    b = dict(a, score=0, prompt_tokens=100)
    st = s.compare(cfg, [(a, b), (dict(a, example_id="y"), dict(b, example_id="y"))])
    assert st["clusters"] == 1 and st["lo"] == 1 and st["right_over_left_tokens"] == 10


def test_retry_audit():
    cells = [dict(hash="h", rows=[dict(id=k) for k in "abcd"], fixed=False)]
    rows = [dict(id="h:" + k, status=t, git_dirty=False) for k, t in
            zip("aabc", ["failed", "ok", "skipped", "failed"])]
    a = d.coverage(cells, rows, 4, d.config())
    assert a["final"] == dict(ok=1, skipped=1, failed=1, missing=1)
    assert a["recovered"] == 1 and not a["complete"]


def test_projection_and_throughput():
    cfg = d.config()
    c = dict(hash="h", kv="f16", task="x", length="64k", fixed=False,
             rows=[dict(id=str(i), tokens=60000, prefix=59000) for i in range(5)])
    t = dict(total_s=3000, prepare_s=1, prompt_tok_per_s=1000, prompt_n=60000)
    last = {"h:" + str(i): dict(id=i, prompt_tokens=60000, status="ok", timings=t, git_dirty=False) for i in range(5)}
    assert d.project(cfg, [c], last, 0)["n"] == 35
    assert d.project(cfg, [c], last, 18000)["n"] == 30
    assert d.project(cfg, [c], last, 19000)["n"] is None
    ref = {"32768": dict(prompt_tok_per_s=3000)}
    assert d.check_batch([c], last, cfg, ref)["ratio"] == 3
    with pytest.raises(ValueError, match="prefix"):
        d.check_batch([c, c], last, cfg, ref)
    t["prompt_tok_per_s"] = 999
    with pytest.raises(RuntimeError, match="throughput"):
        d.check_batch([c], last, cfg, ref)


def test_pilot_resume_and_full(tmp_path, monkeypatch):
    import pcm.env
    import pcm.readers.server as server

    cfg = d.config()
    cfg.update(exp="test", pilot_n=2, candidates=[3], fixed_n=3)
    m = d.method(cfg, 65536, "f16", False)
    cell = dict(task="synth:S2_multikey", length="64k", fixed=False, kv="f16", hash="h", m=m, backend=m["backend"],
                rows=[dict(id=str(i), tokens=65000) for i in range(3)])
    plan = dict(cells=[cell])
    monkeypatch.setattr(d, "ROOT", tmp_path)
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(pcm.env, "collect_env", lambda: dict(git_dirty=False))
    monkeypatch.setattr(server, "total_vram_used_mib", lambda: 900)
    monkeypatch.setattr(d, "preflight", lambda *a: dict(total_vram_gib=24))
    monkeypatch.setattr(d, "benchmark", lambda *a: {"32768": dict(prompt_tok_per_s=2900)})
    monkeypatch.setattr(d, "examples", lambda *a: cell["rows"][:a[3]])
    engine = SimpleNamespace(vram=lambda: dict(peak_device_used_gib=19))
    monkeypatch.setattr(d.Session, "method_for", lambda *a: SimpleNamespace(engine=engine))
    monkeypatch.setattr(d.R, "make_method", lambda m: SimpleNamespace(reader_key=lambda: 1))
    monkeypatch.setattr(d.R, "release_readers", lambda: None)

    def simulated(*a, examples, **kw):
        for item in examples:
            d.JsonlLog(tmp_path / "runs.jsonl").append(dict(id=d.row_id(cell, item), status="ok",
                git_dirty=False, prompt_tokens=65000, timings=dict(total_s=30, prepare_s=1, prompt_tok_per_s=2000)))

    monkeypatch.setattr(d.R, "run", simulated)
    d.execute(cfg, plan, "pilot", True, {}, tmp_path)
    record = tmp_path / "pilot_recovery.json"
    d.atomic_write_json(record, dict(plan=d.digest(plan), reserve_seconds=115))
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.json*")}
    d.execute(cfg, plan, "full", True, {}, tmp_path, dry_run=True)
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob("*.json*")}
    d.atomic_write_json(record, dict(plan=d.digest(plan), reserve_seconds=cfg["cap_hours"] * 3600))
    with pytest.raises(ValueError, match="interruption exceeds"):
        d.execute(cfg, plan, "full", True, {}, tmp_path, dry_run=True)
    d.atomic_write_json(record, dict(plan=d.digest(plan), reserve_seconds=115))
    for stage in ["pilot", "full", "full"]:
        d.execute(cfg, plan, stage, True, {}, tmp_path)
    assert len(d.journal(tmp_path)) == 3
    assert d.read(tmp_path / "audit_full.json")["complete"]


def test_dense_ecl_missing_native_length():
    ref = dict(chance=0, ecl='16k')
    curve = {'8k': 1., '64k': 1., '128k': 1.}
    result = s.dense_ecl(curve, ref, ['64k', '128k'])
    assert result['dense'] == '8k'
    assert result['stopped_at'] == {'length': '16k', 'reason': 'not measured'}
    assert result['pt'] == '16k'
    curve.update({'16k': .9, '32k': .89})
    assert s.dense_ecl(curve, ref, ['64k', '128k'])['dense'] == '16k'
