"""Keep RL problems a capable model can solve to the reference answer (torch-free).

The first PEARL run trained on problems as they came. University WebInstruct problems include
wrong or malformed reference answers, and 62% of them were never solved by any student. With
all four students of a group failing, the solve-rate objective is flat, so nothing pays for
tutoring longer. The SFT notebook already drops problems its teacher can't solve; this does the
same before RL, with the judge model (already running) as the solver.

`check_problems` walks the train problems in a seeded order and stops once it has kept enough
for the run, so an 80-step run checks ~600-900 problems, not all 2,000. Every verdict is saved
to `checked.jsonl` and reused on a restart.
"""

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from tutor_rl.episode import ChatModel, Problem
from tutor_rl.sft import teacher_plan_attempts


def check_problems(
    solver: ChatModel,
    problems: Sequence[Problem],
    needed: int,
    cache: Path,
    *,
    seed: int = 0,
    attempts: int = 2,
    batch: int = 96,
    progress: Callable[[int, int, int], None] | None = None,
) -> list[Problem]:
    """Problems the solver gets right within `attempts` tries, until `needed` are kept.

    `progress(checked, kept, total)` is called after each batch."""
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    order = list(problems)
    random.Random(seed).shuffle(order)
    kept = [p for p in order if done.get(p.id, {}).get("ok")]
    todo = [p for p in order if p.id not in done]
    cache.parent.mkdir(parents=True, exist_ok=True)
    while len(kept) < needed and todo:
        chunk, todo = todo[:batch], todo[batch:]
        finals: dict[str, list] = {p.id: [] for p in chunk}
        solved: set[str] = set()
        left = list(chunk)
        for _ in range(attempts):  # retry only the misses
            if not left:
                break
            for p, a in zip(left, teacher_plan_attempts(solver, left), strict=True):
                finals[p.id].append(a["final"])
                if a["ok"]:
                    solved.add(p.id)
            left = [p for p in left if p.id not in solved]
        with cache.open("a", encoding="utf-8") as f:
            for p in chunk:
                ok = p.id in solved
                row = {"id": p.id, "ok": ok, "source": p.source, "level": p.level,
                       "answer": p.answer, "solver_finals": finals[p.id]}  # fmt: skip
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[p.id] = row
                if ok:
                    kept.append(p)
        if progress:
            progress(len(done), len(kept), len(order))
    return [p for p in order if done.get(p.id, {}).get("ok")]


def check_summary(cache: Path) -> dict:
    """Kept share per level/source, from `checked.jsonl`."""
    rows = [json.loads(x) for x in cache.read_text(encoding="utf-8").splitlines() if x.strip()]
    by: dict[str, list[int]] = {}
    for r in rows:
        key = f"{r['level']} / {r['source'].split('/')[0]}"
        k = by.setdefault(key, [0, 0])
        k[0] += r["ok"]
        k[1] += 1
    return {"checked": len(rows), "kept": sum(r["ok"] for r in rows),
            "by_source": {k: f"{a}/{b}" for k, (a, b) in sorted(by.items())}}  # fmt: skip
