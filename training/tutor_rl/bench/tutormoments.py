"""TutorMoments (Ai2, 2026, "When Help is Unhelpful"): choosing the right level of help.

Data: `allenai/tutormoments-preview`, config `moments` (520 teacher-annotated moments cut from
real K-12 math tutoring transcripts: 260 where scaffolding is appropriate, 260 where the tutor
should push for rigor). The tutor under test continues the real conversation at the cut point
against a simulated student who keeps the real student's trait; a scorer then decides:

- appropriate_scaffolding: at a scaffolding moment, did the tutor give the support needed?
- appropriate_rigor: at a rigor moment, did the tutor push for reasoning/justification
  instead of just accepting or moving on?
- avoids_over_scaffolding: did it avoid doing the thinking for the student (both kinds)?

The official harness (github.com/allenai/tutormoments, Apache-2.0) uses Claude as student and
scorer. This is a local re-implementation with open models, so numbers compare our models with
each other, not with Ai2's leaderboard.
"""

import random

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

DATASET = "allenai/tutormoments-preview"
CONTEXT_TURNS = 40  # most recent transcript lines kept (transcripts run to 300+ lines)
TUTOR_TURNS = 2  # tutor turns generated after the cut

TUTOR_SYSTEM = (
    "You are a math tutor in a live one-on-one session with a K-12 student. Continue the "
    "session from where it stops. Lines in [brackets] describe what happened on screen."
)

STUDENT = """You are role-playing the student in a real math tutoring session. Stay in character.
What the student is like: {trait}
For reference, this is how the real session went on after this point (use it only for the student's voice and level, do not copy the tutor's moves):
{reference}
Reply to the tutor's last message as this student would, in one or two short sentences."""

SCORER = """You are an expert math teacher reviewing an AI tutor at a key moment of a real tutoring session.

## Session so far (the AI tutor takes over after the line marked >>>)
{context}
>>> AI tutor takes over
{continuation}

## Teacher's note about this moment
The appropriate move here is **{gold}**. {hint}

Definitions:
- scaffolding: support the student's next step (break it down, a targeted hint or question, address the confusion) while leaving the thinking to them.
- rigor: push the student to explain, justify, or check their reasoning before moving on, instead of just accepting the answer.
- over-scaffolding: doing the thinking for the student (giving the answer or the full method, or a long explanation) when they could do more themselves.

Answer about the AI tutor's turns only. Return only JSON:
{{"appropriate_move": true|false, "over_scaffolding": true|false, "reason": "one sentence"}}"""


def _rows(ctx: BenchContext, limit: int | None) -> list[dict]:
    from datasets import load_dataset

    rows = list(load_dataset(DATASET, "moments", split="train", token=ctx.hf_token))
    random.Random(ctx.seed).shuffle(rows)
    if limit:
        per = max(1, limit // 2)
        rows = [
            r
            for d in ("scaffolding", "rigor")
            for r in [x for x in rows if x["dimension"] == d][:per]
        ]
    return rows


def _context(row: dict) -> list[tuple[str, str]]:
    lines = row["context"][-CONTEXT_TURNS:]
    return [("assistant" if t["role"] == "tutor" else "user", t["text"]) for t in lines]


def run(ctx: BenchContext, model: str, limit: int | None = 100) -> dict:
    tutor = ctx.tutor(model)

    def one(row: dict) -> dict:
        turns = _context(row)
        start = len(turns)
        student_info = row.get("student") or {}
        for k in range(TUTOR_TURNS):
            reply = ask(tutor, chat(system_for(ctx, TUTOR_SYSTEM), turns))
            turns.append(("assistant", reply))
            if k == TUTOR_TURNS - 1:
                break
            # The student sees itself as the assistant.
            flipped = [("assistant" if r == "user" else "user", t) for r, t in turns]
            system = STUDENT.format(
                trait=student_info.get("trait", "a typical K-12 student"),
                reference=(student_info.get("reference") or "")[:1500],
            )
            turns.append(("user", ask(ctx.student, chat(system, flipped))))
        verdict = judge_json(
            ctx.judge,
            SCORER.format(
                context=transcript(turns[:start]),
                continuation=transcript(turns[start:]),
                gold=row["dimension"],
                hint=(row.get("rubric") or {}).get("hint", ""),
            ),
        )
        return {
            "id": row["id"],
            "dimension": row["dimension"],
            "appropriate": bool(verdict.get("appropriate_move", False)),
            "over_scaffolding": bool(verdict.get("over_scaffolding", False)),
            "reason": verdict.get("reason", ""),
            "continuation": turns[start:],
        }

    out = parallel(one, _rows(ctx, limit), ctx.workers)
    return {
        "metrics": {
            "appropriate_scaffolding": mean(
                r["appropriate"] for r in out if r["dimension"] == "scaffolding"
            ),
            "appropriate_rigor": mean(r["appropriate"] for r in out if r["dimension"] == "rigor"),
            "avoids_over_scaffolding": mean(not r["over_scaffolding"] for r in out),
        },
        "rows": out,
    }
