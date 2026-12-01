"""D1 checks on the CPU: configurations, method hashes, prompt identity fields, and the vendor YaRN recipe."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_phase_a_configs_hash_as_their_rows():
    import run_d1

    cfg = run_d1.load_config()  # raises if a copied configuration no longer hashes to its rows' hash
    assert {pa["hash"] for pa in cfg["phase_a"].values()} == {"c6b62789d4b7", "ca2cfd763dd9", "a435bc8ee970"}


def test_e15_methods_are_phase_a_plus_backend():
    import run_d1

    from pcm.eval.runner import method_hash
    from pcm.tasks.common import config_hash

    cfg = run_d1.load_config()
    ms = run_d1.e15_methods(cfg)
    assert len(ms) == 4 and len({method_hash(m) for m in ms.values()}) == 4
    for (cond, engine), m in ms.items():
        base = cfg["phase_a"][cfg["e15"]["conditions"][cond]["phase_a"]]["config"]
        stripped = {k: v for k, v in m.items() if k not in ("backend", "name")}
        assert config_hash(stripped) == config_hash({k: v for k, v in base.items() if k != "name"})
        assert m["backend"]["reader"] == cfg["e15"]["engines"][engine]
        assert method_hash(m) != config_hash(m)  # the backend enters through its resolved identity


def test_e16_reader_key_and_phase_a_key():
    import run_d1

    from pcm.eval.runner import make_method

    cfg = run_d1.load_config()
    m = make_method(run_d1.e16_method(cfg))
    assert m.reader_key() == ("reader", "bfloat16", 4.0, 32768)
    assert m.phase_a_key() == ("reader", "bfloat16", 4.0)
    e2 = make_method(cfg["phase_a"]["dense_yarn"]["config"])
    assert e2.reader_key() == ("reader", "bfloat16", 4.0)  # Phase A's key, hence its prompt hashes, unchanged


def test_ids_shas_match_phase_a_prompt_sha():
    import torch

    import run_d1

    from pcm.eval.runner import make_method

    cfg = run_d1.load_config()
    ex = {"benchmark": "synth", "task": "S2_multikey", "max_new_tokens": 16}
    ids = torch.arange(100, dtype=torch.long)
    a = make_method(cfg["phase_a"]["pcm_text"]["config"])
    b = make_method(run_d1.e15_methods(cfg)[("pcm-text-128k", "bf16")])
    a.stops = b.stops = [151643, 151645]
    assert b.ids_shas(ex, ids)["hf_prompt_sha"] == a.prompt_sha(ex, ids)
    assert b.ids_shas(ex, ids)["prompt_ids_sha"] == a.ids_shas(ex, ids)["prompt_ids_sha"]


def test_vendor_yarn_recipe_changes_the_ramp():
    """Factor 4 with original 32,768 against Phase A's 40,960: same attention scaling, a shifted interpolation ramp."""
    import torch
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    from pcm.hub import model_path
    from pcm.models import apply_yarn, shipped_rope

    path = model_path("reader")
    shipped = shipped_rope(path)
    out = {}
    for orig in (40960, 32768):
        c = AutoConfig.from_pretrained(path)
        apply_yarn(c, 4, shipped["rope_theta"], orig)
        assert c.max_position_embeddings == 4 * orig
        inv, scale = ROPE_INIT_FUNCTIONS["yarn"](c, torch.device("cpu"))
        out[orig] = (inv.double(), float(scale))
    assert out[40960][1] == pytest.approx(out[32768][1])  # 0.1 ln 4 + 1, both
    changed = (~torch.isclose(out[40960][0], out[32768][0], rtol=1e-6, atol=0)).nonzero().flatten().tolist()
    # The ramp (pairs between the rounded correction dimensions) moves down by one pair (section 1.3, I1), and every
    # pair inside it gets a lower frequency: pairs 24-40 of 64, wavelengths of about 1.1K to 35K tokens.
    assert changed == list(range(24, 41)), changed
    ratio = out[32768][0][changed] / out[40960][0][changed]
    assert float(ratio.max()) < 0.96 and float(ratio.min()) == pytest.approx(0.85, abs=1e-6)
