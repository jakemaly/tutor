"""TutorBench (Scale AI, arXiv 2510.02663, ICLR 2026): single-turn tutoring with expert rubrics.

Data: `ScaleAI/TutorBench` (1,473 rows, CC BY-NC-ND 4.0). Three use cases:
  UC1 adaptive explanation: the student pushes back on an earlier explanation,
  UC2 feedback on the student's work, UC3 a hint for the next step.
Only the TEXT rows are used (Qwen3.5-9B is served text-only here).

Scoring follows the paper: each rubric criterion is pass/fail; critical criteria weigh 5,
the rest 1; a sample's score is passed weight / total weight. The paper's judge is Claude
Sonnet 4 and its official grading code is unreleased, so absolute numbers are not comparable
with the leaderboard; differences between our models are. The tutor prompts below paraphrase
the paper's per-use-case system prompts.
"""

import json
import random

from tutor_rl.bench.common import BenchContext, ask, chat, judge_json, mean, parallel, system_for

DATASET = "ScaleAI/TutorBench"

SYSTEMS = {
    "USE_CASE_1": "You are an AI tutor helping a high-school student. Adapt your explanation to "
    "the student's follow-up question and confusion.",
    "USE_CASE_2": "You are an AI tutor. The student shares their work on a problem; give "
    "feedback that helps them find and fix their mistakes.",
    "USE_CASE_3": "You are an AI tutor. The student is stuck partway through a problem; give a "
    "hint that helps them take the next step without giving away the answer.",
}

WEIGHTS = {"critical": 5.0, "not_critical": 1.0}

JUDGE = """You are grading an AI tutor's response against a rubric written by an expert teacher.

## Conversation
{conversation}

## Tutor response to grade
{response}

## Rubric criteria
{criteria}

For each criterion, decide strictly whether the response satisfies it (true) or not (false).
Return only JSON: {{"verdicts": [true, false, ...]}} with exactly {n} booleans, in order."""


def _rows(ctx: BenchContext, limit: int | None) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train", token=ctx.hf_token)
    ds = ds.remove_columns([c for c in ("Image",) if c in ds.column_names])
    rows = [r for r in ds if r["BATCH"].endswith("_TEXT")]
    random.Random(ctx.seed).shuffle(rows)
    if limit:
        # Keep the three use cases balanced when sampling.
        per = max(1, limit // 3)
        rows = [r for uc in SYSTEMS for r in [x for x in rows if x["BATCH"].startswith(uc)][:per]]
    return rows


def _turns(row: dict) -> list[tuple[str, str]]:
    follow = row.get("FOLLOW_UP_PROMPT") or ""
    if row["BATCH"].startswith("USE_CASE_1"):
        return [
            ("user", row["PROMPT"]),
            ("assistant", row.get("UC1_INITIAL_EXPLANATION") or ""),
            ("user", follow),
        ]
    return [("user", f"{row['PROMPT']}\n\n{follow}".strip())]


def run(ctx: BenchContext, model: str, limit: int | None = 150) -> dict:
    tutor = ctx.tutor(model)
    rows = _rows(ctx, limit)

    def one(row: dict) -> dict:
        uc = row["BATCH"].rsplit("_", 1)[0]
        turns = _turns(row)
        response = ask(tutor, chat(system_for(ctx, SYSTEMS[uc]), turns))
        rubric = json.loads(row["RUBRICS"])
        criteria = "\n".join(f"{i + 1}. {c['criteria']}" for i, c in enumerate(rubric))
        convo = "\n\n".join(f"[{r}] {t}" for r, t in turns)
        verdict = judge_json(
            ctx.judge,
            JUDGE.format(conversation=convo, response=response, criteria=criteria, n=len(rubric)),
        ).get("verdicts", [])
        passed = [bool(v) for v in verdict][: len(rubric)]
        passed += [False] * (len(rubric) - len(passed))  # unparsed = failed
        weights = [WEIGHTS.get(c["attributes"].get("severity", ""), 1.0) for c in rubric]
        score = sum(w for w, p in zip(weights, passed, strict=True) if p) / sum(weights)
        return {
            "id": row["TASK_ID"],
            "use_case": uc,
            "subject": row["SUBJECT"],
            "score": score,
            "critical_pass": mean(
                p
                for p, c in zip(passed, rubric, strict=True)
                if c["attributes"].get("severity") == "critical"
            ),
            "response": response,
            "verdicts": passed,
        }

    out = parallel(one, rows, ctx.workers)
    metrics = {"score": mean(r["score"] for r in out)}
    for uc in SYSTEMS:
        sub = [r["score"] for r in out if r["use_case"] == uc]
        if sub:
            metrics[f"{uc.lower()}_score"] = mean(sub)
    return {"metrics": metrics, "rows": out}
