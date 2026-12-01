"""Disk check for Phase D (prompt D0, step 5).

Free space on the project drive, on the drive of the Hugging Face cache and on the drive of the
GGUF files; the regenerable caches under data/cache by kind, with the ten largest; and the
download plan of the specification (section 4.6) against what is already on disk.
Writes results/D0_setup/disk.json.

Usage: python scripts/d0_disk.py
"""
from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

GIB = 1024**3

# Section 4.6, sizes in GB as the specification gives them (est. where it says so).
PLAN = [
    ("Qwen3-8B Q8_0", 8.7, "reader_8b"),
    ("Qwen3-8B BF16 GGUF (E17 reference)", 16.4, "reader_8b_bf16"),
    ("Qwen3-8B Q6_K", 6.7, "reader_8b_q6k"),
    ("Qwen3-8B Q4_K_M", 5.0, "reader_8b_q4km"),
    ("Qwen3-8B UD-Q4_K_XL", 5.1, "reader_8b_ud_q4kxl"),
    ("Qwen3-8B IQ4_XS", 4.6, "reader_8b_iq4xs"),
    ("Qwen3-4B Q8_0", 4.3, "reader_4b"),
    ("Qwen3-4B-Instruct-2507 Q8_0", 4.3, "reader_4b_2507"),
    ("Qwen3-14B Q4_K_M", 9.0, "reader_14b"),
    ("Qwen3-1.7B BF16 GGUF", 3.4, "reader_1p7b_gguf"),
    ("HF config and tokenizer of every reader", 0.05, None),
    ("llama.cpp Windows CUDA release", 0.3, None),
    ("Code repositories (16 pinned archives)", 3.0, None),
    ("LongCodeBench data", 0.3, None),
    ("BABILong 512K and 1M, qa1-qa5", 3.5, None),
    ("New synthetic and code documents, new index caches", 12.0, None),
]


def tree_bytes(path: Path) -> tuple[int, int]:
    n = total = 0
    for dp, _, files in os.walk(path):
        for f in files:
            n += 1
            total += os.path.getsize(os.path.join(dp, f))
    return n, total


def main() -> None:
    from pcm.env import collect_env
    from pcm.hub import hub_cache_dir
    from pcm.readers import load_readers, reader_entry
    from pcm.runlog import atomic_write_json

    cfg = load_readers()
    drives = {"project": REPO_ROOT, "hf_cache": hub_cache_dir(), **{f"gguf_{k}": Path(v) for k, v in cfg["roots"].items()}}
    free = {k: {"path": str(p), "drive": p.drive or p.anchor, "free_gib": round(shutil.disk_usage(p).free / GIB, 1),
                "total_gib": round(shutil.disk_usage(p).total / GIB, 1)} for k, p in drives.items()}

    caches = []
    cache_root = REPO_ROOT / "data" / "cache"
    for top in sorted(cache_root.iterdir()):
        if not top.is_dir():
            continue
        if top.name == "index":
            for unit_dir in top.glob("*/*/*"):  # tok-*/emb-*/u*s*
                for kind in sorted(unit_dir.iterdir()):
                    if kind.is_dir() and kind.name == "graph":
                        for g in sorted(kind.iterdir()):
                            n, b = tree_bytes(g)
                            caches.append({"cache": str(g.relative_to(REPO_ROOT)).replace("\\", "/"), "files": n, "bytes": b,
                                           "what": "text-graph edges (Phase A, parked)"})
                n = b = 0
                for shard in unit_dir.iterdir():
                    if shard.is_dir() and shard.name != "graph":
                        sn, sb = tree_bytes(shard)
                        n += sn
                        b += sb
                caches.append({"cache": str(unit_dir.relative_to(REPO_ROOT)).replace("\\", "/") + "/<shard>", "files": n,
                               "bytes": b, "what": "per-document unit embeddings and BM25 inputs (reused by every reader)"})
        else:
            n, b = tree_bytes(top)
            caches.append({"cache": str(top.relative_to(REPO_ROOT)).replace("\\", "/"), "files": n, "bytes": b, "what": top.name})
    n, b = tree_bytes(REPO_ROOT / "data" / "synth")
    caches.append({"cache": "data/synth", "files": n, "bytes": b, "what": "synthetic test and train sets (make_data.py)"})
    caches.sort(key=lambda c: -c["bytes"])
    for c in caches:
        c["gib"] = round(c["bytes"] / GIB, 2)

    on_disk = {}
    for name, gb, key in PLAN:
        if key is None:
            continue
        sect = "readers" if key in cfg["readers"] else "variants_8b"
        e = cfg[sect][key]
        path = reader_entry(key, cfg)["gguf_path"] if sect == "readers" else \
            Path(cfg["roots"][e["gguf"].split(":")[0]]) / e["gguf"].split(":", 1)[1]
        on_disk[name] = {"path": str(path), "present": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None}
    plan = [{"item": n, "spec_gb": gb, "on_disk": on_disk.get(n, {}).get("present")} for n, gb, _ in PLAN]
    present = {"BABILong 512K and 1M, qa1-qa5", "LongCodeBench data", "HF config and tokenizer of every reader",
               "llama.cpp Windows CUDA release"}
    for p in plan:
        if p["on_disk"] is None and p["item"] in present:
            p["on_disk"] = True
    still_gb = sum(p["spec_gb"] for p in plan if not p["on_disk"])
    out = {
        "free": free, "caches": caches, "ten_largest": caches[:10], "plan": plan,
        "still_to_come_gb": round(still_gb, 1),
        "project_drive_free_after_plan_gib": round(free["project"]["free_gib"] - still_gb * 1e9 / GIB, 1),
        "threshold_gb": 25, "env": collect_env(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(REPO_ROOT / "results" / "D0_setup" / "disk.json", out)
    for k, v in free.items():
        print(f"{k:10s} {v['path']}: {v['free_gib']} GiB free of {v['total_gib']}")
    for c in caches[:10]:
        print(f"  {c['gib']:7.2f} GiB  {c['cache']}  ({c['what']})")
    print(f"still to come: {out['still_to_come_gb']} GB; project drive free after the plan: "
          f"{out['project_drive_free_after_plan_gib']} GiB (threshold 25)")


if __name__ == "__main__":
    main()
