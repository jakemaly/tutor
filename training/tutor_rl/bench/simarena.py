"""SimulatorArena, math tutoring (Dou et al., arXiv 2510.05444, EMNLP 2025; github.com/microsoft/SimulatorArena, MIT).

The benchmark set is 50 MATH problems, each from a real human-study participant. A user
simulator conditioned on that participant plays the student; the assistant is scored on
whether the student ends with the right answer, interaction quality (1-10) and turns.

Local re-implementation: the simulator is conditioned on the participant fields stored with
each benchmark item (math expertise, why they asked for help, their real first message and
initial attempt). The official simulator uses separately extracted knowledge/interaction
profiles and gpt-5-mini; ours is the held-out open student, so numbers compare our models,
not the leaderboard. Problems come from the MATH dataset via `nlile/hendrycks-MATH-benchmark`
(the repo ships them redacted; `unique_id` matches its `question_location`).
"""

import json
import re
import urllib.request

from tutor_rl.bench.common import (
    BenchContext,
    ask,
    chat,
    judge_json,
    mean,
    parallel,
    system_for,
    transcript,
)
from tutor_rl.rewards import answers_match, last_boxed

REPO = "microsoft/SimulatorArena"
COMMIT = "main"  # resolved to a sha in the results' provenance
BENCH = "data/math_tutoring_annotations_redacted_for_benchmarking.json"
MATH = "nlile/hendrycks-MATH-benchmark"
MAX_STUDENT_TURNS = 10
DONE = "FINAL ANSWER:"

TUTOR_SYSTEM = "You are a helpful AI assistant tutoring a student on a math problem."

STUDENT = """You are simulating a real person who asked an AI tutor for help with this math problem. Stay in character and never reveal you are simulated.

Problem:
{problem}

About you: math background "{expertise}". Why you asked for help: "{why}".
Your first message to the tutor was: "{first}"
Your own initial attempt (may be empty): "{attempt}"

Talk like this person: same length, tone and level. Work with the tutor until you think you can solve the problem. When you are ready, write your own final answer on a new line as "{done} <answer>" and stop. Do not copy an answer the tutor states without understanding it."""

QUALITY = """Rate how good this AI tutor was for this student on a 1-10 scale (10 = an excellent human tutor: guided the student to understand and solve it themselves, clear, patient, accurate, not overbearing).

Problem: {problem}

## Conversation
{conversation}

Return only JSON: {{"rating": <1-10>, "reason": "one sentence"}}"""


def _bench(ctx: BenchContext) -> list[dict]:
    cache = ctx.cache_dir / "simarena" / "bench.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{BENCH}"
        with urllib.request.urlopen(url, timeout=120) as r:
            cache.write_bytes(r.read())
    return json.loads(cache.read_text(encoding="utf-8"))


def _problems(ctx: BenchContext) -> dict[str, dict]:
    from datasets import load_dataset

    out = {}
    for split in ("train", "test"):
        for r in load_dataset(MATH, split=split, token=ctx.hf_token):
            out[r["unique_id"]] = r
    return out


def _final_answer(text: str) -> str | None:
    boxed = last_boxed(text)
    if boxed:
        return boxed
    m = re.search(re.escape(DONE) + r"\s*(.+)", text)
    return m.group(1).strip().strip("$").strip() if m else None


def run(ctx: BenchContext, model: str, limit: int | None = 50) -> dict:
    tutor = ctx.tutor(model)
    math = _problems(ctx)
    items = [r for r in _bench(ctx) if r.get("question_location") in math][: limit or None]

    def one(item: dict) -> dict:
        prob = math[item["question_location"]]
        first = (item.get("user_queries") or [""])[0]
        system = STUDENT.format(
            problem=prob["problem"],
            expertise=item.get("math_expertise", ""),
            why=item.get("why_ask_tutor", ""),
            first=first,
            attempt=(item.get("turk_initial_solution") or "")[:600],
            done=DONE,
        )
        turns: list[tuple[str, str]] = [("user", f"{prob['problem']}\n\n{first}")]
        answer = None
        for _ in range(MAX_STUDENT_TURNS):
            turns.append(("assistant", ask(tutor, chat(system_for(ctx, TUTOR_SYSTEM), turns))))
            flipped = [("assistant" if r == "user" else "user", t) for r, t in turns]
            reply = ask(ctx.student, chat(system, flipped))
            turns.append(("user", reply))
            if DONE in reply:
                answer = _final_answer(reply)
                break
        rating = judge_json(
            ctx.judge, QUALITY.format(problem=prob["problem"], conversation=transcript(turns))
        ).get("rating")
        try:
            rating = float(rating)
        except (TypeError, ValueError):
            rating = None
        return {
            "id": item["question_location"],
            "level": prob.get("level"),
            "correct": bool(answer) and answers_match(answer, prob["answer"]),
            "student_answer": answer,
            "gold": prob["answer"],
            "quality": rating,
            "student_turns": sum(r == "user" for r, _ in turns),
            "turns": turns,
        }

    out = parallel(one, items, ctx.workers)
    return {
        "metrics": {
            "correctness_rate": mean(r["correct"] for r in out),
            "interaction_quality": mean(r["quality"] for r in out),
            "student_turns": mean(r["student_turns"] for r in out),
        },
        "rows": out,
    }
