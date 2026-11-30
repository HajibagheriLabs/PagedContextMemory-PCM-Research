"""Smoke test of the Phase D primary reader (prompt D0, step 12).

Qwen3-8B Q8_0 through llama-server answers "What is the capital of France?" greedily,
thinking off (chat template with enable_thinking=False, prompt sent as token ids), and the
server's peak VRAM is printed. Writes results/D0_setup/smoke.json.

Usage: python scripts/d0_smoke.py [--reader reader_8b]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reader", default="reader_8b")
    ap.add_argument("--ctx", type=int, default=32768)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pcm.env import collect_env
    from pcm.health import preflight
    from pcm.hub import load_assets
    from pcm.models import encode_text, stop_ids
    from pcm.readers import reader_entry
    from pcm.readers.llamacpp import LlamaCppReader
    from pcm.runlog import atomic_write_json

    pre = preflight(min_free_vram_gib=12.0, min_free_ram_gib=2.0, disk_path=REPO_ROOT)
    question = load_assets()["smoke"]["question"]
    entry = reader_entry(args.reader)
    tok = AutoTokenizer.from_pretrained(entry["hf_dir_path"])
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = encode_text(tok, text).tolist()
    block = {"type": "llamacpp", "reader": args.reader, "ctx_size": args.ctx}
    with LlamaCppReader(block, log_dir=REPO_ROOT / "logs" / "D0_setup", tokenizer=tok) as engine:
        g = engine.generate(ids, 32, stop_ids(tok))
        vram = engine.vram()
        ready = engine.server.ready_s
        ident = engine.identity()
    out = {"reader": args.reader, "gguf_sha256": ident["gguf_sha256"], "quant": ident["quant"],
           "llamacpp_tag": ident["llamacpp_tag"], "server_args": ident.get("command_args"),
           "prompt_text": text, "prompt_tokens": len(ids), "answer": g.text, "answer_ids": g.ids, "stop": g.stop,
           "timings": g.timings, "server_ready_s": ready, "vram": vram, "preflight": pre,
           "env": collect_env(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    atomic_write_json(REPO_ROOT / "results" / "D0_setup" / "smoke.json", out)
    print(f"prompt ({len(ids)} tokens):\n{text}")
    print(f"answer: {g.text!r}  (stop: {g.stop}, {len(g.ids)} tokens)")
    print(f"server peak VRAM: {vram.get('peak_server_gib'):.2f} GiB above the baseline "
          f"(device peak {vram.get('peak_device_used_gib'):.2f} GiB)")


if __name__ == "__main__":
    main()
