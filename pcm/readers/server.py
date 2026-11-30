"""llama-server process management (specification v2, rules 5.5.1 to 5.5.4).

Only pcm/readers/ talks to an engine. A server is started from a method configuration's
`backend` block: every argument that can change an answer is set explicitly (the binary's
defaults would otherwise adjust layers and context to the free memory, keep an 8 GiB host
prompt cache, or pick the number of slots), environment overrides (LLAMA_ARG_*) are
removed, and the full command line is part of the reader's identity, hence of the method
hash. Output goes to a log file under logs/.

Failures follow Phase A's classification: a lost GPU raises GpuLost (the caller exits with
code 75 and never retries in a loop); out of memory or another error is raised as
ServerError with its kind, so the caller records it for that example, restarts the server
once and goes on.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from pcm.health import GpuLost, nvidia_smi_query

REPO_ROOT = Path(__file__).resolve().parents[2]

# Server arguments every run sets explicitly, with the values used unless the backend block overrides them.
DEFAULT_ARGS = {
    "n_gpu_layers": "all",   # every layer on the GPU
    "fit": "off",            # never let the server change unset arguments to fit memory
    "flash_attn": "on",
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "parallel": 1,           # one slot: no batching across requests
    "batch_size": 2048,      # logical batch: the prompt is processed in blocks of at most 2,048 tokens
    "ubatch_size": 512,
    "cache_ram": 0,          # no host-RAM prompt cache (16 GB of RAM on this machine)
    "seed": 0,
}
_LOST_LOG_MARKERS = ("cuda error", "device lost", "unspecified launch failure", "an illegal memory access",
                     "cudaerrorlaunchfailure", "gpu has fallen off")
_OOM_LOG_MARKERS = ("out of memory", "failed to allocate", "cudamalloc failed", "unable to allocate")


class ServerError(RuntimeError):
    """The server failed for this request or did not start. kind: "oom" or "error"."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_command(exe: Path, gguf: Path, ctx_size: int, port: int, args: dict, log_file: Path) -> list[str]:
    """The llama-server command line for these arguments (keys as in DEFAULT_ARGS plus rope settings)."""
    a = {**DEFAULT_ARGS, **(args or {})}
    cmd = [str(exe), "-m", str(gguf), "-c", str(int(ctx_size)),
           "-ngl", str(a["n_gpu_layers"]), "--fit", str(a["fit"]), "-fa", str(a["flash_attn"]),
           "-ctk", str(a["cache_type_k"]), "-ctv", str(a["cache_type_v"]),
           "-np", str(int(a["parallel"])), "-b", str(int(a["batch_size"])), "-ub", str(int(a["ubatch_size"])),
           "-cram", str(int(a["cache_ram"])), "--seed", str(int(a["seed"])),
           "--no-context-shift", "--no-webui", "--host", "127.0.0.1", "--port", str(int(port)),
           "--log-file", str(log_file)]
    rope = a.get("rope")
    if rope:
        cmd += ["--rope-scaling", str(rope["scaling"])]
        if rope.get("scale") is not None:
            cmd += ["--rope-scale", f'{float(rope["scale"]):g}']
        if rope.get("orig_ctx") is not None:
            cmd += ["--yarn-orig-ctx", str(int(rope["orig_ctx"]))]
    for extra in a.get("extra", []) or []:
        cmd.append(str(extra))
    return cmd


def identity_args(cmd: list[str]) -> list[str]:
    """The command line without what does not change answers (paths of binary, log and model; port)."""
    out, skip = [], False
    drop_value = {"--port", "--log-file", "-m"}
    for i, tok in enumerate(cmd):
        if i == 0:
            continue
        if skip:
            skip = False
            continue
        if tok in drop_value:
            skip = True
            continue
        out.append(tok)
    return out


def total_vram_used_mib() -> float | None:
    rows = nvidia_smi_query("memory.used")
    if not rows:
        return None
    try:
        return float(rows[0][0])
    except (ValueError, IndexError):
        return None


class VramSampler:
    """Samples the device's used memory every `interval` seconds; peak minus the baseline taken
    before the server started is the server's footprint (Windows reports no per-process figure)."""

    def __init__(self, baseline_mib: float | None, interval: float = 0.25):
        self.baseline = baseline_mib
        self.interval = interval
        self.peak_total = baseline_mib or 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            v = total_vram_used_mib()
            if v is not None and v > self.peak_total:
                self.peak_total = v
            self._stop.wait(self.interval)

    def reset(self):
        self.peak_total = total_vram_used_mib() or self.peak_total

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def report(self) -> dict:
        peak = self.peak_total
        return {"peak_device_used_gib": peak / 1024 if peak else None,
                "baseline_device_used_gib": None if self.baseline is None else self.baseline / 1024,
                "peak_server_gib": None if (self.baseline is None or not peak) else (peak - self.baseline) / 1024}


class LlamaServer:
    """One llama-server process for one model and one argument set."""

    def __init__(self, exe: Path, gguf: Path, ctx_size: int, args: dict | None = None, log_dir: Path | None = None,
                 name: str = "llama-server", startup_timeout: float = 600.0, request_timeout: float = 3600.0):
        self.exe, self.gguf, self.ctx_size = Path(exe), Path(gguf), int(ctx_size)
        self.args = dict(args or {})
        self.log_dir = Path(log_dir or REPO_ROOT / "logs" / "llama_server")
        self.name = name
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.log_file: Path | None = None
        self.cmd: list[str] = []
        self.vram: VramSampler | None = None
        self.restarts = 0
        self.ready_s: float | None = None

    # ---- lifecycle ----
    def start(self) -> "LlamaServer":
        if not self.exe.is_file():
            raise ServerError(f"llama-server not found: {self.exe}")
        if not self.gguf.is_file():
            raise ServerError(f"GGUF not found: {self.gguf}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_file = self.log_dir / f"{self.name}-{stamp}-{self.port}.log"
        self.cmd = build_command(self.exe, self.gguf, self.ctx_size, self.port, self.args, self.log_file)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
        baseline = total_vram_used_mib()
        self.vram = VramSampler(baseline)
        stdout = (self.log_dir / f"{self.name}-{stamp}-{self.port}.stdout.log").open("w", encoding="utf-8")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=stdout, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(self.exe.parent), creationflags=flags)
        self._stdout = stdout
        self._wait_healthy()
        self.ready_s = time.perf_counter() - t0
        return self

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._raise_from_log(f"llama-server exited with code {self.proc.returncode} during startup")
            try:
                with urllib.request.urlopen(self.url("/health"), timeout=5) as r:
                    if r.status == 200 and json.loads(r.read() or b"{}").get("status") == "ok":
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(0.5)
        self.stop()
        raise ServerError(f"llama-server not healthy after {self.startup_timeout:.0f} s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self.proc = None
        if getattr(self, "_stdout", None):
            self._stdout.close()
            self._stdout = None
        if self.vram is not None:
            self.vram.stop()

    def restart(self) -> None:
        self.stop()
        self.restarts += 1
        self.start()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---- requests ----
    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url(path), data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.request_timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            kind = "oom" if any(m in body.lower() for m in _OOM_LOG_MARKERS) else "error"
            self._check_gpu()
            raise ServerError(f"HTTP {e.code} from {path}: {body[:500]}", kind) from e
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if not self.alive():
                self._raise_from_log(f"llama-server died during {path}")
            self._check_gpu()
            raise ServerError(f"{path} failed: {e}") from e

    def get(self, path: str, timeout: float = 30.0) -> dict:
        with urllib.request.urlopen(self.url(path), timeout=timeout) as r:
            return json.loads(r.read())

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        out = self.post("/tokenize", {"content": text, "add_special": add_special, "parse_special": parse_special})
        return [int(t if isinstance(t, int) else t["id"]) for t in out["tokens"]]

    # ---- failure classification (rule 5.5.2) ----
    def log_tail(self, n_bytes: int = 20000) -> str:
        texts = []
        for p in (self.log_file, self.log_file and self.log_file.with_suffix(".stdout.log")):
            if p and Path(p).is_file():
                with Path(p).open("rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - n_bytes))
                    texts.append(f.read().decode("utf-8", "replace"))
        return "\n".join(texts)

    def _check_gpu(self) -> None:
        if nvidia_smi_query("name") is None:
            raise GpuLost("nvidia-smi cannot reach the driver after a llama-server failure")

    def _raise_from_log(self, message: str) -> None:
        tail = self.log_tail()
        low = tail.lower()
        self._check_gpu()
        if any(m in low for m in _OOM_LOG_MARKERS):
            raise ServerError(f"{message}: out of memory\n{tail[-2000:]}", "oom")
        if any(m in low for m in _LOST_LOG_MARKERS):
            raise GpuLost(f"{message}: CUDA failure in the server log\n{tail[-2000:]}")
        raise ServerError(f"{message}\n{tail[-2000:]}", "error")


def llama_server_version(exe: Path) -> str:
    out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60,
                         env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")})
    return (out.stdout + out.stderr).strip()
