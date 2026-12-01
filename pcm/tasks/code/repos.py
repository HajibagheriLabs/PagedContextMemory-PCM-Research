"""Code repositories of the own code suite (specification, section 6.2; rule 5.5.5).

Each repository is pinned by commit and fetched once as a zip archive into data/repos/ (git-ignored); nothing reads
the network at run time. configs/code_repos.yaml records, per chosen repository, the archive URL, the commit, the tag
it was taken from, the archive's sha256 and the measurements that decided the choice.

- latest_release_tag: the highest version tag of a repository (numbers separated by dots or underscores, optionally
  after "v", "rel_" or "<repository name>-"; release candidates and other suffixed tags left out), with its commit.
- github_metadata: the license and the bytes per language that GitHub reports (Python share).
- download: resumable fetch of an archive (HTTP Range when the server honours it), then sha256.
- iter_python_files: the .py files of an archive, as text, with their path inside the repository.
- license_of: the license named by the archive's license file (MIT, BSD-2/3-Clause, Apache-2.0 or other).
- measure: files, parse results and Qwen3 tokens of the .py source.

A .py file is *usable* when it decodes as UTF-8 and parses with this interpreter's `ast` (Python 3.11); documents
are built from usable files only, and the size rule counts their tokens.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

USER_AGENT = "pcm-code-suite/1.0"
VERSION_TAG = r"^(?:v|rel_|{repo}-)?(\d+(?:[._]\d+)*)$"


def archive_url(owner: str, repo: str, commit: str) -> str:
    return f"https://github.com/{owner}/{repo}/archive/{commit}.zip"


def archive_name(owner: str, repo: str, commit: str) -> str:
    return f"{owner}__{repo}__{commit[:12]}.zip"


def latest_release_tag(owner: str, repo: str) -> dict:
    """{"tag", "commit"} of the highest version tag (`git ls-remote --tags`; annotated tags peeled to the commit)."""
    out = subprocess.run(["git", "ls-remote", "--tags", f"https://github.com/{owner}/{repo}.git"],
                         capture_output=True, text=True, check=True, timeout=300).stdout
    refs: dict[str, str] = {}
    for line in out.splitlines():
        sha, ref = line.split("\t")
        name = ref.removeprefix("refs/tags/")
        if name.endswith("^{}"):
            refs[name[:-3]] = sha  # the peeled commit wins over the tag object
        else:
            refs.setdefault(name, sha)
    best = None
    pattern = re.compile(VERSION_TAG.format(repo=re.escape(repo)))
    for name, sha in refs.items():
        m = pattern.match(name)
        if not m:
            continue
        key = tuple(int(x) for x in re.split(r"[._]", m.group(1)))
        if best is None or key > best[0]:
            best = (key, name, sha)
    if best is None:
        raise LookupError(f"{owner}/{repo}: no version tag")
    return {"tag": best[1], "commit": best[2]}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def github_metadata(owner: str, repo: str) -> dict:
    """License (SPDX id as GitHub reports it) and the Python share of the bytes GitHub counts per language."""
    info = _get_json(f"https://api.github.com/repos/{owner}/{repo}")
    langs = _get_json(f"https://api.github.com/repos/{owner}/{repo}/languages")
    total = sum(langs.values())
    return {"github_license": (info.get("license") or {}).get("spdx_id"), "languages_bytes": langs,
            "python_share": round(langs.get("Python", 0) / total, 4) if total else None}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, log=print, attempts: int = 8) -> str:
    """Fetch `url` to `dest` (resuming a partial `.part` file when the server honours Range); returns the sha256."""
    dest = Path(dest)
    if dest.is_file():
        return sha256_file(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                mode = "ab" if (have and r.status == 206) else "wb"
                if mode == "wb" and have:
                    log(f"{dest.name}: the server ignored the range request; starting again")
                with part.open(mode) as f:
                    for block in iter(lambda: r.read(1 << 20), b""):
                        f.write(block)
            zipfile.ZipFile(part).testzip()  # a cut archive fails here
            part.replace(dest)
            return sha256_file(dest)
        except Exception as e:  # noqa: BLE001 - network failures are retried; the last one is raised
            log(f"{dest.name}: attempt {attempt} failed ({type(e).__name__}: {e})")
            if attempt == attempts:
                raise
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError("unreachable")


def _top(zf: zipfile.ZipFile) -> str:
    """The single top-level folder GitHub puts every file of an archive under."""
    tops = {n.split("/", 1)[0] for n in zf.namelist()}
    if len(tops) != 1:
        raise ValueError(f"expected one top-level folder, found {sorted(tops)[:5]}")
    return tops.pop() + "/"


def iter_python_files(archive: Path) -> Iterator[tuple[str, str | None, str]]:
    """(path inside the repository, text or None, status) of every .py file, in path order.
    status: "ok", "decode" (not UTF-8) or "parse" (not valid Python 3.11)."""
    with zipfile.ZipFile(archive) as zf:
        top = _top(zf)
        names = sorted(n for n in zf.namelist() if n.endswith(".py") and not n.endswith("/"))
        for n in names:
            raw = zf.read(n)
            path = n[len(top):]
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                yield path, None, "decode"
                continue
            text = text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
            try:
                ast.parse(text)
            except (SyntaxError, ValueError):
                yield path, text, "parse"
                continue
            yield path, text, "ok"


LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "COPYING", "LICENSE/LICENSE")


def classify_license(text: str) -> str:
    """The license whose text comes first in the file (a license file may append the notices of bundled code)."""
    t = " ".join(text.split())
    marks = {
        "Apache-2.0": [m.start() for m in re.finditer(r"Apache License,? Version 2\.0", t)],
        "MIT": [m.start() for m in re.finditer(r"Permission is hereby granted, free of charge", t)],
        "BSD": [m.start() for m in re.finditer(r"Redistribution and use in source and binary forms", t)],
    }
    first = {k: min(v) for k, v in marks.items() if v}
    if not first:
        return "other"
    kind = min(first, key=first.get)
    if kind != "BSD":
        return kind
    # BSD: three clauses when a non-endorsement clause follows the first BSD text before any other license starts
    stop = min([v for k, v in first.items() if k != "BSD" and v > first["BSD"]] + [len(t)])
    part = t[first["BSD"]:stop]
    return "BSD-3-Clause" if re.search(r"Neither the name|The name of .{0,80} may not be used|names of its contributors may", part) else "BSD-2-Clause"


def license_of(archive: Path) -> dict:
    """The license file at the top of the archive and what it is."""
    with zipfile.ZipFile(archive) as zf:
        top = _top(zf)
        for name in LICENSE_FILES:
            if top + name in zf.namelist():
                return {"file": name, "license": classify_license(zf.read(top + name).decode("utf-8", "replace"))}
    return {"file": None, "license": "other"}


def measure(archive: Path, tokenizer, batch: int = 256) -> dict:
    """Counts and Qwen3 tokens of the archive's .py files (usable files, and every decodable file)."""
    counts = {"ok": 0, "decode": 0, "parse": 0}
    tokens = {"ok": 0, "parse": 0}
    chars_ok = 0
    largest: list[tuple[int, str]] = []
    pending: list[tuple[str, str, str]] = []

    def flush():
        enc = tokenizer([t for _, t, _ in pending], add_special_tokens=False)["input_ids"]
        for (path, _, status), ids in zip(pending, enc):
            tokens[status] += len(ids)
            if status == "ok":
                largest.append((len(ids), path))
        pending.clear()

    for path, text, status in iter_python_files(archive):
        counts[status] += 1
        if text is None:
            continue
        if status == "ok":
            chars_ok += len(text)
        pending.append((path, text, status))
        if len(pending) >= batch:
            flush()
    if pending:
        flush()
    largest.sort(reverse=True)
    return {"py_files": sum(counts.values()), "usable_files": counts["ok"], "undecodable_files": counts["decode"],
            "unparsable_files": counts["parse"], "usable_tokens": tokens["ok"], "unparsable_tokens": tokens["parse"],
            "usable_chars": chars_ok, "largest_files": [{"path": p, "tokens": n} for n, p in largest[:5]]}
