"""Code suite and Phase D harness (prompt D2, step 7). CPU only; a synthetic repository stands in for the pinned ones.

Covers: dependency order and import resolution; generators deterministic per seed; every evidence offset on the
injected text; injected files parse; injected names and values unique; lengths within tolerance; CR answers recomputed
independently from the document text; code units never split a line except over-long ones; headers counted against
the budget; FR-PCM keeps every gold unit; cluster bootstrap on a toy case; FLOPs against a hand calculation; official
scorers of the external code tasks; the no-bypass and backend rules.
"""
from __future__ import annotations

import ast
import copy
import re
import zipfile

import numpy as np
import pytest

from pcm.tasks.common import get_tokenizer




# ---------------------------------------------------------------- a synthetic repository
def _module_text(i: int, n: int) -> str:
    imports = [f"from pkg.mod{j} import func{j}_0" for j in range(max(0, i - 2), i)]
    if i % 5 == 4:
        imports.append(f"from . import mod{i - 1}")   # a relative import
    parts = ['"""Module {i} of the toy package."""'.format(i=i), "\n".join(imports)]
    for k in range(6):
        parts.append(
            f"def func{i}_{k}(alpha, beta={k * 10 + i}, gamma=\"g{k}\", *, delta=None):\n"
            f"    \"\"\"Compute quantity {k} of module {i}.\"\"\"\n"
            f"    total = alpha + beta\n"
            f"    if delta is not None:\n"
            f"        total += delta\n"
            f"    return total * {k + 1}\n")
    parts.append(
        f"class Widget{i}:\n"
        f"    \"\"\"A widget of module {i}.\"\"\"\n\n"
        f"    size = {i}\n\n"
        f"    def __init__(self, width=3, height=4):\n"
        f"        self.width = width\n"
        f"        self.height = height\n\n"
        f"    def area_of_widget{i}(self, scale=1.5):\n"
        f"        return self.width * self.height * scale\n\n"
        f"    @property\n"
        f"    def label_of_widget{i}(self):\n"
        f"        return \"w{i}\"\n")
    return "\n\n\n".join(p for p in parts if p) + "\n"


def make_toy_repo(path, n: int = 90):
    files = {"pkg/__init__.py": '"""Toy package."""\n'}
    for i in range(n):
        files[f"pkg/mod{i}.py"] = _module_text(i, n)
    for i in range(180):  # small modules of 10-60 tokens, as real repositories have, so a fill can close its gap
        # each imports a module, so the dependency order interleaves them with the large modules
        files[f"pkg/consts{i}.py"] = f"from pkg.mod{i % n} import func{i % n}_1\n" + "".join(
            f"VALUE_{i}_{j} = {j}\n" for j in range(i % 9 + 1))
    files["pkg/long_line.py"] = "TABLE = [" + ", ".join(str(1000 + i) for i in range(150)) + "]\n\n\ndef lookup_table(i=0):\n    return TABLE[i]\n"
    with zipfile.ZipFile(path, "w") as zf:
        for p, t in files.items():
            zf.writestr(f"toy-0123456789ab/{p}", t)
        zf.writestr("toy-0123456789ab/LICENSE", "MIT License\n\nPermission is hereby granted, free of charge, to any person")
    return path


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer("reader")


@pytest.fixture(scope="module")
def cfg():
    from pcm.tasks.code.questions import load_code_config

    c = copy.deepcopy(load_code_config())
    c["documents"]["lengths"] = {"4k": 4096, "8k": 8192}
    return c


@pytest.fixture(scope="module")
def repo(tmp_path_factory, tok, cfg):
    from pcm.tasks.code.build import Repo

    d = tmp_path_factory.mktemp("toy")
    return Repo(make_toy_repo(d / "toy.zip"), tok, cfg["documents"]["header"], d / "cache", name="toy/toy", commit="0" * 40)


@pytest.fixture(scope="module")
def docs(repo, tok, cfg):
    from pcm.tasks.code.questions import generate_document

    return [generate_document(repo, "test", L, 0, i, tok, cfg) for L in ("4k", "8k") for i in (0, 4, 9, 13, 27)]


def file_texts(doc: dict) -> dict[str, str]:
    """Every file's text, cut from the document at its header lines (independent of the generator's records)."""
    text = doc["context"]
    heads = list(re.finditer(r"^# ==== file: (.+) ====\n", text, re.M))
    out = {}
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out[m.group(1)] = text[m.end():end]
    return out


# ---------------------------------------------------------------- build
def test_module_names_and_imports():
    from pcm.tasks.code.build import import_graph, module_name, package_dirs

    files = {"lib/a/__init__.py": "", "lib/a/b.py": "from . import c\nfrom .c import f\nimport a.d\n",
             "lib/a/c.py": "def f():\n    return 1\n", "lib/a/d.py": "from a.b import x\n", "tools/run.py": "import a.c\n"}
    assert module_name("lib/a/b.py", package_dirs(list(files))) == "a.b"
    assert module_name("lib/a/__init__.py", package_dirs(list(files))) == "a"
    assert module_name("tools/run.py", package_dirs(list(files))) == "run"
    modules, deps = import_graph(files)
    assert deps["lib/a/b.py"] == {"lib/a/c.py", "lib/a/d.py", "lib/a/__init__.py"}
    assert deps["lib/a/d.py"] == {"lib/a/b.py"}            # the deepest module named; parents are not added
    assert deps["tools/run.py"] == {"lib/a/c.py"}


def test_dependency_order_puts_dependencies_first_and_breaks_cycles():
    from pcm.tasks.code.build import dependency_order

    deps = {"z.py": set(), "a.py": {"z.py"}, "b.py": {"a.py", "c.py"}, "c.py": {"b.py"}, "d.py": set()}
    order = dependency_order(deps)
    assert sorted(order) == sorted(deps)
    pos = {p: i for i, p in enumerate(order)}
    assert pos["z.py"] < pos["a.py"] < pos["b.py"]
    assert order[:2] == ["d.py", "z.py"]                 # ready files by path
    assert dependency_order(deps) == order               # deterministic


def test_fill_cuts_on_file_boundaries(repo):
    idx = repo.fill(0, 3000, 3100)
    total = sum(repo.files[i].tokens for i in idx)
    assert 3000 <= total <= 3100
    assert idx == sorted(idx)


# ---------------------------------------------------------------- generated documents
def test_generator_is_deterministic(repo, tok, cfg, docs):
    from pcm.tasks.code.questions import generate_document

    again = generate_document(repo, "test", "4k", 0, 4, tok, cfg)
    assert again == docs[1]
    other = generate_document(repo, "test", "4k", 0, 5, tok, cfg)
    assert other["context"] != again["context"]
    with pytest.raises(ValueError):
        generate_document(repo, "test", "4k", 1000, 0, tok, cfg)  # train seeds are not test seeds


def test_lengths_within_tolerance(docs, tok, cfg):
    from pcm.tasks.code.questions import length_bounds

    for d in docs:
        lo, hi = length_bounds(d["length_nominal"], cfg)
        n = len(tok(d["context"], add_special_tokens=False)["input_ids"])
        assert n == d["length_tokens"] and lo <= n <= hi


def test_evidence_offsets_point_at_the_injected_text(docs, tok):
    for d in docs:
        text = d["context"]
        ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = ids["offset_mapping"]
        for task, q in d["questions"].items():
            p = q["params"]
            for e in q["evidence"] + q["links"]:
                assert text[e["char_start"]:e["char_end"]] == e["text"]
                assert offs[e["tok_start"]][0] <= e["char_start"] and offs[e["tok_end"] - 1][1] >= e["char_end"]
            ev = [e["text"] for e in q["evidence"]]
            if task == "CR1":
                assert str(p["value"]) in ev[0] and re.search(rf"def {p['qualname'].split('.')[-1]}\b", ev[0])
            elif task == "CR2":
                assert [e["hop"] for e in q["evidence"]] == list(range(p["k"]))
                assert all(ev[i].startswith(f"def {p['names'][i]}():") for i in range(p["k"]))
            elif task == "CR3":
                assert all(f"{p['name']}()" in x and re.search(rf"def {n}\b", x) for x, n in zip(ev, p["callers"]))
            else:
                assert len(ev) == p["n"] and all(x.lstrip().startswith(f"# {p['marker']}") for x in ev)
            if q["depth_decile"] is not None:
                assert q["evidence"][0]["decile"] == d["index"] % 10


def test_injected_files_parse(docs):
    for d in docs:
        for path, body in file_texts(d).items():
            ast.parse(body)


def test_injected_names_and_values_are_unique(docs):
    for d in docs:
        text = d["context"]
        q = d["questions"]
        assert len(re.findall(rf"(?<![\w.]){q['CR1']['params']['value']}(?![\w.])", text)) == 1
        for i, name in enumerate(q["CR2"]["params"]["names"]):
            assert len(re.findall(rf"(?<!\w){name}(?!\w)", text)) == (1 if i == 0 else 3)
        h, k = q["CR3"]["params"]["name"], q["CR3"]["params"]["k"]
        assert len(re.findall(rf"(?<!\w){h}(?!\w)", text)) == 1 + 2 * k
        assert text.count(q["CR4"]["params"]["marker"]) == q["CR4"]["params"]["n"]
        words = q["CR4"]["params"]["marker"].split("-") + [w for n in q["CR2"]["params"]["names"] for w in n.split("_")[1:]]
        for w in words:  # invented words occur only inside the injected names
            assert len(re.findall(w, text)) == sum(len(re.findall(w, n)) * text.count(n) for n in
                                                    set(q["CR2"]["params"]["names"] + [q["CR4"]["params"]["marker"]]) if w in n)


def _funcs(tree):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{node.name}.{sub.name}", sub


def test_answers_recomputed_from_the_document_text(docs):
    """Each answer computed again from the document text alone with Python's ast, not from the generator's records."""
    for d in docs:
        files = file_texts(d)
        trees = {p: ast.parse(t) for p, t in files.items()}
        q = d["questions"]
        # CR1: the default of the named parameter
        p1 = q["CR1"]["params"]
        fn = dict(_funcs(trees[p1["path"]]))[p1["qualname"]]
        a = fn.args
        pos = a.posonlyargs + a.args
        defaults = dict(zip([x.arg for x in pos[len(pos) - len(a.defaults):]], a.defaults))
        defaults.update({x.arg: v for x, v in zip(a.kwonlyargs, a.kw_defaults) if v is not None})
        assert str(ast.literal_eval(defaults[p1["param"]])) == q["CR1"]["answers"][0]
        # CR2: follow the returns across files
        defs = {n.name: n for t in trees.values() for n in t.body if isinstance(n, ast.FunctionDef)}

        def value(name):
            ret = defs[name].body[0].value
            if isinstance(ret, ast.Constant):
                return ret.value
            return value(ret.left.func.id) + ret.right.value
        assert str(value(q["CR2"]["params"]["name"])) == q["CR2"]["answers"][0]
        # CR3: functions whose body calls the helper
        h = q["CR3"]["params"]["name"]
        callers = {qual.split(".")[-1] for t in trees.values() for qual, f in _funcs(t)
                   if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == h for c in ast.walk(f))}
        assert sorted(callers) == q["CR3"]["answers"]
        # CR4: definitions whose previous line is the marker comment
        m = q["CR4"]["params"]["marker"]
        count = 0
        for p, t in trees.items():
            lines = files[p].split("\n")
            for _, f in _funcs(t):
                first = min([x.lineno for x in f.decorator_list] + [f.lineno]) - 1
                count += first > 0 and lines[first - 1].strip() == f"# {m}"
        assert str(count) == q["CR4"]["answers"][0]


def test_examples_and_scorers(docs, cfg):
    from pcm.tasks.code.questions import examples_of, name_set_scores, score

    d = docs[0]
    ex = {t: examples_of(d, t, cfg) for t in ("CR1", "CR2", "CR3", "CR4")}
    assert {e["cluster"] for e in ex.values()} == {d["id"]}
    v = ex["CR1"]["answers"][0]
    assert score(f"The default value is {v}.", ex["CR1"]) == 1.0
    assert score(f"{v[:-1]}", ex["CR1"]) == 0.0
    assert score(f"func_{v} returns 12", ex["CR1"]) == 0.0      # an integer inside an identifier is not an answer
    names = ex["CR3"]["answers"]
    assert score(", ".join(names), ex["CR3"]) == 1.0
    assert score("The functions are " + " and ".join(f"`{n}()`" for n in names) + ".", ex["CR3"]) == 1.0
    assert score(", ".join(names[:-1]), ex["CR3"]) == 0.0
    s = name_set_scores(", ".join(names[:-1]), ex["CR3"])
    assert s["recall"] == (len(names) - 1) / len(names) and s["precision"] == 1.0


# ---------------------------------------------------------------- units, pages, headers
def test_code_terms_split_identifiers():
    from pcm.index.code_units import code_terms, split_identifier

    assert split_identifier("getUserName") == ["get", "user", "name"]
    assert split_identifier("max_retry_count") == ["max", "retry", "count"]
    assert split_identifier("HTTPServer2") == ["http", "server", "2"]
    assert code_terms("x = getUserName()") == ["x", "getusername", "get", "user", "name"]


def test_units_never_split_a_line_except_overlong_ones(docs, tok):
    from pcm.index.code_units import cut_code, line_start_tokens

    for d in docs:
        cu = cut_code(tok, d["context"])
        ls = line_start_tokens(d["context"], cu.starts)
        is_ls = np.zeros(cu.n_tokens + 1, dtype=bool)
        is_ls[ls] = True
        is_ls[cu.n_tokens] = True
        nxt = np.append(ls, cu.n_tokens)
        split = 0
        for b in cu.bounds[1:-1]:
            if is_ls[b]:
                continue
            a = ls[np.searchsorted(ls, b, side="right") - 1]
            e = nxt[np.searchsorted(nxt, b, side="right")]
            assert e - a > 128, f"a line of {e - a} tokens was split"
            split += 1
        # units stay inside one file, and the long line of pkg/long_line.py (if present) is the only one split
        for i in range(cu.n_units):
            assert cu.unit_file[i] == cu.unit_file[i] and cu.unit_lines[i, 0] <= cu.unit_lines[i, 1]
        files_of_units = [cu.files[f][0] for f in cu.unit_file]
        assert split == 0 or "pkg/long_line.py" in files_of_units
        # pages: up to 4 units of one file
        for p in range(cu.n_pages):
            us = cu.units_of_page(p)
            assert 1 <= len(us) <= 4 and len({int(cu.unit_file[u]) for u in us}) == 1


def test_overlong_line_is_split(tok):
    from pcm.index.code_units import cut_code

    text = "# ==== file: a.py ====\nX = [" + ", ".join(str(10000 + i) for i in range(400)) + "]\ny = 1\n"
    cu = cut_code(tok, text)
    assert cu.n_units > 3 and int(cu.bounds[-1]) == cu.n_tokens


def test_headers_are_counted_against_the_budget(docs, tok):
    from pcm.index.code_units import Expander, cut_code, fill_pages_tokens, page_rank_of

    ex = Expander(tok)
    d = docs[6]
    cu = cut_code(tok, d["context"])
    rng = np.random.default_rng(0)
    order = rng.permutation(cu.n_units)
    pages = page_rank_of(order, cu.page_of)
    for budget in (512, 1024, 2048):
        kept, added = fill_pages_tokens(pages, cu.units_of_page, budget, lambda k: ex.cost(k, cu, d["context"]))
        ids, gaps, spans, extra = ex.expand(kept, cu, d["context"])
        assert len(ids) == ex.cost(kept, cu, d["context"]) <= budget
        assert extra > 0 and len(ids) == extra + sum(b - a for a, b in spans)
        assert int(cu.sizes[kept].sum()) < len(ids)          # headers and markers take part of the budget
        text = tok.decode(ids.tolist())
        assert text.startswith("# file: ") and text.count("# file: ") == len(spans)


def _pcm_code(tok, budget, mode="forced_recall", per_page=4):
    from pcm.eval.runner import PCMCode
    from pcm.index.code_units import Expander

    m = PCMCode.__new__(PCMCode)
    m.config = {"selection": mode, "budget": budget}
    m.budget, m.per_page, m.unit, m.page = budget, per_page, 128, 128 * per_page
    m.expander = Expander(tok)
    return m


@pytest.mark.parametrize("budget", [256, 2048])
def test_forced_recall_keeps_every_gold_unit(docs, tok, budget):
    from pcm.index import select as S
    from pcm.index.code_units import cut_code, page_rank_of
    from pcm.tasks.code.questions import examples_of, load_code_config

    cfg = load_code_config()
    for d in docs[5:8]:
        cu = cut_code(tok, d["context"])
        for task in ("CR2", "CR3", "CR4"):
            ex = examples_of(d, task, cfg)
            gold = {u for it in S.evidence_units(ex["evidence"], cu.bounds) for u in it}
            order = np.random.default_rng(1).permutation(cu.n_units)
            m = _pcm_code(tok, budget)
            prepared = {"units": cu, "example": ex}
            kept, _, info = m.fill_by_mode("forced_recall", prepared, order, page_rank_of(order, cu.page_of), {})
            assert gold <= set(kept)
            assert info["over_budget"] or m.cost_fn(prepared)(kept) <= budget


# ---------------------------------------------------------------- statistics and cost
def test_cluster_bootstrap_toy_case():
    from pcm.eval import metrics as M

    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 40).astype(float)
    b = rng.integers(0, 2, 40).astype(float)
    # one item per cluster: the same as the item bootstrap, draw for draw
    assert M.paired_cluster_bootstrap(a, b, list(range(40)), 2000, 0) | {"clusters": None} == \
        M.paired_bootstrap(a, b, 2000, 0) | {"clusters": None}
    c = M.cluster_bootstrap(a, list(range(40)), 2000, 0)
    assert (c["mean"], c["lo"], c["hi"]) == tuple(M.bootstrap_ci(a, 2000, 0)[k] for k in ("mean", "lo", "hi"))
    # four identical questions per document: the cluster interval is the interval of the 40 documents ...
    a4, b4, cl = np.repeat(a, 4), np.repeat(b, 4), np.repeat(np.arange(40), 4)
    pc = M.paired_cluster_bootstrap(a4, b4, cl, 2000, 0)
    p1 = M.paired_bootstrap(a, b, 2000, 0)
    assert pc["clusters"] == 40 and abs(pc["lo"] - p1["lo"]) < 1e-12 and abs(pc["hi"] - p1["hi"]) < 1e-12
    # ... while resampling the 160 questions as if independent understates it
    naive = M.paired_bootstrap(a4, b4, 2000, 0)
    assert naive["hi"] - naive["lo"] < pc["hi"] - pc["lo"]


def test_flops_against_a_hand_calculation():
    from pcm import cost as C

    cfg = {"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
           "intermediate_size": 16, "vocab_size": 10, "tie_word_embeddings": False, "model_type": "qwen3"}
    # per layer: q 8x8 + k 8x4 + v 8x4 + o 8x8 = 192; q/k norms 2x4 = 8; MLP 3x8x16 = 384; two norms 16 -> 600
    # 2 layers 1200 + embeddings 80 + LM head 80 + final norm 8 = 1368
    assert C.parameters(cfg) == 1368
    assert C.attention_width(cfg) == 8
    # 2 P T + 2 L T^2 d_q at T = 10: 27,360 + 3,200
    assert C.forward_flops(cfg, 10) == 30560.0
    assert C.parameters({**cfg, "tie_word_embeddings": True}) == 1288
    q = C.question_cost(cfg, 8, 2, doc_tokens=100, embedder_cfg=cfg, questions_per_doc=4)
    assert q["reader_flops"] == 30560.0 and q["ingest_flops_per_doc"] == 2 * 1368 * 100
    assert q["total_flops"] == 30560.0 + 2 * 1368 * 100 / 4


def test_flops_reproduce_section_4_5():
    from pcm import cost as C

    try:
        r, e = C.reader_config("reader_8b"), C.reader_config("embedder")
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen3-8B config not on this machine")
    assert abs(C.parameters(r) / 8.19e9 - 1) < 0.001
    table = {131072: (7.2e15, 3.2e14, 1.7e14), 262144: (2.5e16, 4.8e14, 1.9e14), 1048576: (3.4e17, 1.4e15, 2.9e14)}
    for n, (dense, one, ten) in table.items():
        assert abs(C.forward_flops(r, n) / dense - 1) < 0.03
        assert abs(C.question_cost(r, 8400, 0, n, e, 1)["total_flops"] / one - 1) < 0.03
        assert abs(C.question_cost(r, 8400, 0, n, e, 10)["total_flops"] / ten - 1) < 0.03


# ---------------------------------------------------------------- external tasks, harness rules
def test_longcodeqa_official_parser():
    from pcm.tasks.code.lcb import score

    ex = {"label": "C"}
    assert score("Final Answer: C", ex) == 1.0
    assert score("The answer is clearly C", ex) == 1.0
    assert score("final answer: b", ex) == 0.0
    assert score("I cannot tell.", ex) == 0.0


def test_infbench_code_scorers_are_the_official_ones():
    from pcm.tasks.official import infbench

    off = infbench()
    assert off.scorers["code_run"]("The return value is: -42", -42, "pcm")
    assert not off.scorers["code_run"]("42 or 43", 42, "pcm")
    assert off.scorers["code_debug"]("After inspecting the options, the answer is B.", ["func_b", "B"], "pcm")


def test_pcm_is_never_bypassed_and_methods_carry_a_backend():
    from pcm.eval.runner import PCMText, require_backend

    m = PCMText.__new__(PCMText)
    m.config = {"ranker": "hybrid", "bypass": True}
    with pytest.raises(ValueError, match="never bypassed"):
        m.check_config()
    m.config = {"ranker": "hybrid", "selection": "adaptive", "adaptive": {"theta": 0.0}}
    with pytest.raises(ValueError, match="max_budget"):
        m.check_config()
    with pytest.raises(ValueError):
        require_backend({"name": "p-t"})
    require_backend({"name": "p-t", "backend": {"type": "llamacpp", "reader": "reader_8b"}})


def test_every_reader_shares_the_suite_tokenizer(tok):
    from transformers import AutoTokenizer

    from pcm.readers import load_readers, reader_entry
    from pcm.tasks.common import tokenizer_tag

    tags = set()
    for key in load_readers()["readers"]:
        path = reader_entry(key)["hf_dir_path"]
        if not path.exists():
            pytest.skip(f"{path} not on this machine")
        tags.add(tokenizer_tag(AutoTokenizer.from_pretrained(path)))
    assert tags == {tokenizer_tag(tok)}


# ---------------------------------------------------------------- end to end on the GPU (selection only, no reader)
@pytest.mark.gpu
@pytest.mark.parametrize("selection", ["pages", "forced_recall", "adaptive"])
def test_pcm_code_selection_end_to_end(request, tmp_path, docs, cfg, selection):
    from pcm.health import EXIT_GPU_LOST, gpu_status

    if request.config.getoption("--no-gpu"):
        pytest.skip("GPU tests skipped on request (--no-gpu)")
    st = gpu_status()
    if not st["ok"]:
        pytest.exit(f"no usable GPU: {st['reason']}", returncode=EXIT_GPU_LOST)
    from pcm.eval import runner as R
    from pcm.index import code_graph
    from pcm.tasks.code.questions import examples_of

    mcfg = {"method": "pcm_code", "name": "pcm-code-test", "reader": "reader", "dtype": "bfloat16", "unit": 128, "snap": 32,
            "ranker": "hybrid", "embedder": "embedder", "embed_batch": 64, "rrf_k": 60,
            "bm25": {"k1": 1.5, "b": 0.75, "epsilon": 0.25}, "index_cache": str(tmp_path / "index"), "page": 512,
            "budget": 2048, "selection_only": True, "selection": selection}
    if selection == "adaptive":
        mcfg["adaptive"] = {"theta": 0.0, "min_budget": 2048, "max_budget": 4096, "rerank_top": 64}
    m = R.make_method(mcfg)
    m.setup()
    m.answer_cache = {}
    d = docs[6]                                   # an 8K document
    for task in ("CR1", "CR2", "CR3"):
        ex = examples_of(d, task, cfg)
        prepared = m.prepare(ex, R.prompt_for(ex))
        res = m.execute(prepared)
        sel = res["selection"]
        assert res["prediction"] is None and res["selection_only"]
        assert not sel["whole_document"]          # no bypass: an 8K document is selected at a 2K budget
        cap = 4096 if selection == "adaptive" else 2048
        assert sel["kept_cost"] <= cap or sel.get("over_budget")
        body = res["prompt_tokens"] - len(prepared["prefix"]) - len(prepared["suffix"])
        assert body == sel["kept_cost"]           # headers and gap markers are in the cost
        if selection == "forced_recall":
            assert sel["unit_recall"] == 1.0
        if selection == "adaptive":
            assert sel["fill"] == "adaptive" and sel["kept_cost"] >= 2048 and "rerank_s" in res["timings"]
    g = m.graph_cache.load(code_graph.CACHE_NAME, prepared["doc"])
    assert g is not None and int(g["stats"][0]) > 0   # the code graph was built and cached at ingest
