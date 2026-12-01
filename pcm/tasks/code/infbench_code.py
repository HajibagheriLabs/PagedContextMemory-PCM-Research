"""InfiniteBench Code.Debug and Code.Run (specification, section 6.2) through pcm/tasks/infbench.py.

Same dataset, Features spec and code path as Phase A's InfiniteBench tasks: the official chat-model prompt
(create_msgs of third_party/InfiniteBench/src/eval_utils.py with the "chat" template set), the official label
(get_answer) and scorers (get_score_one_code_debug: the last standalone letter A-J, then answer prefixes;
get_score_one_code_run: the last word as an integer). Answer budgets and chance come from configs/code_tasks.yaml
(D-060: Code.Debug 512 tokens, Code.Run 256). No evidence spans: the benchmark does not mark them.

    examples = load("code_debug", n=None)       # every row, in file order
    examples = load("code_run", n=40)            # 40 rows spread evenly over the file (even_subset), as in Phase A
"""
from __future__ import annotations

from pcm.tasks import infbench

TASKS = infbench.CODE_TASKS


def load(task: str, n: int | None = None, cfg: dict | None = None) -> list[dict]:
    from pcm.eval.runner import load_examples

    if task not in TASKS:
        raise ValueError(f"not an InfiniteBench code task: {task!r}")
    return load_examples(f"infbench:{task}", "full", n, 0, cfg)
