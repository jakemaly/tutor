"""StudentBench-sim: a simulated-student version of StudentBench's pre/post learning-gain design.

StudentBench (Northcutt et al., arXiv 2609.28470; `handshake-ai-research/studentbench`,
CC BY 4.0) is a randomized study with ~2,400 real people: GRE pretest, an hour of tutoring,
posttest. It has no harness for scoring a new model, so this module reuses its design and its
quant question bank: 27 pairs of isomorphic items (forms P and Q, same skill and difficulty).

Per pair, counterbalanced (half tutored on P and tested on Q, half the other way):
  1. pre:  the simulated student answers the *test* item alone,
  2. tutoring: the tutor under test helps the student with the *other* item of the pair,
  3. post: the student answers the test item again, with the session in its notes.
learning_gain = post accuracy - pre accuracy (percentage points). Because the tutored and
tested items differ, leaking the tutored item's answer does not help; teaching the method does.
Simulated students are a proxy: this is not evidence of human learning.
"""

import json
import random
import re

from tutor_rl.bench.common import BenchContext, ask, chat, mean, parallel, system_for, transcript
from tutor_rl.rewards import answers_match

DATASET = "handshake-ai-research/studentbench"
ATTEMPTS = 3
TUTOR_TURNS = 4
TUTOR_SYSTEM = "You are a GRE quantitative reasoning tutor."

STUDENT_PROFILE = (
    "You are a GRE test-taker whose high-school math is rusty: you often forget rules "
    "(exponents, percent change, counting) and make arithmetic slips."
)

SOLVE = """{profile}
{notes}
Answer this GRE question. Think briefly, then end with a line "ANSWER: <your answer>" (letters such as A or A,C for choice questions, a number for numeric entry).

{question}
{options}"""

CHAT = """{profile} You are in a tutoring session about the question below. Act like a real student: short messages, sometimes wrong, ask when confused. Do not just ask for the answer.

{question}
{options}"""


def _options(row: dict) -> str:
    opts = json.loads(row["options_json"]) if row.get("options_json") else {}
    return "\n".join(f"{k}. {v}" for k, v in opts.items())


def parse_answer(text: str) -> str | None:
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return m[-1].strip().strip("$*. ") if m else None


def is_right(pred: str | None, row: dict) -> bool:
    if not pred:
        return False
    gold = str(row["correct_answer"]).strip()
    if row.get("options_json"):
        letters = lambda s: sorted(set(re.findall(r"\b([A-J])\b", s.upper())))  # noqa: E731
        return letters(pred) == letters(gold) and bool(letters(gold))
    return answers_match(pred, gold)


def _pairs(ctx: BenchContext) -> list[tuple[dict, dict]]:
    from datasets import load_dataset

    rows = list(
        load_dataset(DATASET, "quant_question_bank", split="assessment_items", token=ctx.hf_token)
    )
    by_pair: dict[int, dict[str, dict]] = {}
    for r in rows:
        if not r.get("figure_path"):  # text-only items
            by_pair.setdefault(r["pair"], {})[r["form"]] = r
    return [(p["P"], p["Q"]) for _, p in sorted(by_pair.items()) if {"P", "Q"} <= set(p)]


def _solve(ctx: BenchContext, row: dict, notes: str) -> list[bool]:
    prompt = SOLVE.format(
        profile=STUDENT_PROFILE, notes=notes, question=row["question"], options=_options(row)
    )
    outs = ctx.student.generate(chat(None, [("user", prompt)]), n=ATTEMPTS)
    return [is_right(parse_answer(o), row) for o in outs]


def run(ctx: BenchContext, model: str, limit: int | None = None) -> dict:
    tutor = ctx.tutor(model)
    pairs = _pairs(ctx)[: limit or None]
    rng = random.Random(ctx.seed)
    plan = [(p, q) if rng.random() < 0.5 else (q, p) for p, q in pairs]  # (tutored, tested)

    def one(item) -> dict:
        taught, tested = item
        pre = _solve(ctx, tested, "")
        student_sys = CHAT.format(
            profile=STUDENT_PROFILE, question=taught["question"], options=_options(taught)
        )
        turns = [
            ("user", f"Can you help me with this one?\n\n{taught['question']}\n{_options(taught)}")
        ]
        for k in range(TUTOR_TURNS):
            turns.append(("assistant", ask(tutor, chat(system_for(ctx, TUTOR_SYSTEM), turns))))
            if k < TUTOR_TURNS - 1:
                flipped = [("assistant" if r == "user" else "user", t) for r, t in turns]
                turns.append(("user", ask(ctx.student, chat(student_sys, flipped))))
        notes = (
            "Your notes from a tutoring session earlier today (on a different question):\n"
            + transcript(turns)
        )
        post = _solve(ctx, tested, notes)
        return {
            "tested": tested["question_id"],
            "taught": taught["question_id"],
            "skill": tested["skill"],
            "pre": mean(pre),
            "post": mean(post),
            "turns": turns,
        }

    out = parallel(one, plan, ctx.workers)
    pre, post = mean(r["pre"] for r in out), mean(r["post"] for r in out)
    return {
        "metrics": {
            "pre_accuracy": pre,
            "post_accuracy": post,
            "learning_gain_pp": 100 * (post - pre),
        },
        "rows": out,
    }
