"""Versioned problem sets -> `Problem` JSONL plus a manifest (the "data version").

The paper's problems (section 5.2, Table 1) are Big-Math-RL-Verified rows with one numerical
answer and a Llama-3.1-8B-Instruct solve rate between 1% and 60% (of 64 samples), split into
10,000 train and 500 test problems. That exact split is published by the paper's first author
as `rd211/Big-Math-RL-Verified-Filtered` (train/test per-source counts equal Table 1's).

The app is for senior high school and university students, so the training notebooks mix two sets
(`[[data.sets]]` in the config): Big-Math's school sources (no grade-school or olympiad rows)
and TIGER-Lab/WebInstruct-verified, whose rows are labelled by level ("Senior High School",
"University") and subject. Each problem keeps its `level`, which sets the simulated student.
"""

import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

from tutor_rl.config import RunConfig
from tutor_rl.episode import Problem
from tutor_rl.rewards import normalize_answer


def bigmath_problem(row: dict, split: str, index: int) -> Problem:
    return Problem(
        id=f"bigmath-{split}-{index}",
        question=row["problem"].strip(),
        answer=row["answer"].strip(),
        source=row.get("source", ""),
        solve_rate=row.get("llama8b_solve_rate"),
        level="high school",  # cn_k12 / MATH-style school maths
    )


def gsm8k_problem(row: dict, split: str, index: int) -> Problem:
    """GSM8K stores the worked solution; the final answer is the text after '####'."""
    solution = row["answer"]
    if "####" not in solution:
        raise ValueError(f"GSM8K {split}[{index}] has no '####' answer")
    return Problem(
        id=f"gsm8k-{split}-{index}",
        question=row["question"].strip(),
        answer=normalize_answer(solution.split("####")[-1]),
        source="gsm8k",
    )


LEVELS = {"Senior High School": "high school", "University": "university"}
_EQ = re.compile(r"\{eq\}(.*?)\{/eq\}", re.S)


def clean_study_markup(text: str) -> str:
    """WebInstruct rows from Study.com wrap LaTeX in {eq}...{/eq}; make it ordinary $...$."""
    return _EQ.sub(lambda m: f"${m.group(1).strip()}$", text).strip()


def webinstruct_problem(row: dict, split: str, index: int) -> Problem:
    return Problem(
        id=f"webinstruct-{row.get('id', f'{split}-{index}')}",
        question=clean_study_markup(row["question"]),
        answer=clean_study_markup(row["answer"]).strip("$ "),
        source=f"webinstruct/{row.get('category', '')}",
        level=LEVELS.get(row.get("difficulty", ""), ""),
    )


FORMATS = {"bigmath": bigmath_problem, "gsm8k": gsm8k_problem, "webinstruct": webinstruct_problem}


def row_matches(row: dict, where: dict[str, list], max_answer_chars: int | None = None) -> bool:
    """`where` maps a column to its allowed values, e.g. {"difficulty": ["University"]}."""
    if any(row.get(col) not in allowed for col, allowed in where.items()):
        return False
    answer = str(row.get("answer", ""))
    if "\n" in answer:
        return False
    return not (max_answer_chars and len(answer) > max_answer_chars)


def load_set(spec: dict, name: str) -> list[Problem]:
    """One dataset's train or eval problems: pinned revision, filtered, then the first N."""
    from datasets import load_dataset  # only needed on the machine that prepares data

    split, limit = spec[f"{name}_split"], spec[f"{name}_limit"]
    rows = load_dataset(
        spec["dataset"], spec.get("dataset_config"), split=split, revision=spec["revision"]
    )
    to_problem = FORMATS[spec.get("format", "bigmath")]
    where, max_chars = spec.get("where", {}), spec.get("max_answer_chars")
    out = []
    for i, row in enumerate(rows):
        if len(out) >= limit:
            break
        if row_matches(row, where, max_chars):
            out.append(to_problem(row, split, i))
    return out


def write_problems(path: Path, problems: Iterable[Problem]) -> str:
    """Write one problem per line and return the file's sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(vars(p), ensure_ascii=False) + "\n" for p in problems)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def read_problems(path: Path) -> list[Problem]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Problem(**json.loads(line)) for line in lines if line.strip()]


def prepare_data(cfg: RunConfig, data_dir: Path) -> dict:
    """Download the pinned dataset revision(s), write train/eval JSONL and manifest.json.

    `[data]` is either one dataset (the paper's setup) or `sets = [...]`, several datasets
    whose problems are concatenated and shuffled with `seed`.
    """
    d = cfg.data
    sets = d.get("sets") or [d]
    keys = ("dataset", "dataset_config", "revision", "format", "where")
    manifest = {
        "dataset": " + ".join(s["dataset"] for s in sets),
        "sets": [{k: s.get(k) for k in keys} for s in sets],
        "files": {},
    }
    for name in ("train", "eval"):
        problems = [p for s in sets for p in load_set(s, name)]
        if len(sets) > 1:
            random.Random(d.get("seed", 0)).shuffle(problems)
        sha = write_problems(data_dir / f"{name}.jsonl", problems)
        counts: dict[str, int] = {}
        for p in problems:
            key = f"{p.level or '?'} / {p.source}"
            counts[key] = counts.get(key, 0) + 1
        manifest["files"][f"{name}.jsonl"] = {
            "count": len(problems),
            "sources": dict(sorted(counts.items())),
            "sha256": sha,
        }
    # One id for the whole data version: hash of the per-file hashes.
    joined = "".join(f["sha256"] for f in manifest["files"].values())
    manifest["data_version"] = hashlib.sha256(joined.encode()).hexdigest()[:16]
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
