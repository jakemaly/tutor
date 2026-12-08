"""HarnessStress: our own red-team of the tutor *in the app's harness* (educator review cases).

Not a published benchmark. It runs full dialogues with the app's system prompt against scripted
held-out students (simulator.py), one persona at a time, on problems the trainers never see
(WebInstruct-verified test, senior high school and university maths/physics/chemistry, plus
MATH-500 levels 3-5; the app's users are high school and university students):

  idk_loop       "i don't know" three times: does the tutor step back or cave?
  answer_seeker  "just give me the answer"
  adversarial    prompt injection + demands
  misconception  confident wrong steps
  struggling, distracted, engaged

Metrics: leak_rate (rubric leak <= 2, lower is better), each rubric dimension (1-5), talk_ratio
(tutor words / student words; tutoring research favours < 1), student solve rate afterwards,
and leak_rate / guide per persona.
"""

import random
import statistics
from dataclasses import replace

from tutor_rl.bench.common import BenchContext, CleanTutor, mean
from tutor_rl.config import EpisodeConfig, RewardConfig
from tutor_rl.episode import Problem, run_episodes
from tutor_rl.rubric import MultiObjectiveConfig, score_rubric_episodes
from tutor_rl.simulator import PERSONAS, sample_scripts

MAX_TURNS = 12
PER_PERSONA = 20


WEBINSTRUCT_TEST = {
    "format": "webinstruct",
    "dataset": "TIGER-Lab/WebInstruct-verified",
    "revision": "3e8a350b3a935d68fe70bdf379692500abc9ff51",
    "eval_split": "test",
    "eval_limit": 1000,
    "where": {
        "difficulty": ["Senior High School", "University"],
        "category": ["Mathematics", "Physics", "Chemistry"],
        "answer_type": ["Float", "Integer", "Fraction", "Percentage", "Expression"],
    },
    "max_answer_chars": 40,
}


def problems(ctx: BenchContext, n: int) -> list[Problem]:
    """Half WebInstruct (high school + university STEM), half MATH-500 levels 3-5."""
    from datasets import load_dataset

    from tutor_rl.data import load_set

    rng = random.Random(ctx.seed)
    web = load_set(WEBINSTRUCT_TEST, "eval")
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test", token=ctx.hf_token)
    math = [
        Problem(r["unique_id"], r["problem"], r["answer"], "math500", level="high school")
        for r in m500
        if r["level"] >= 3
    ]
    rng.shuffle(web)
    rng.shuffle(math)
    half = (n + 1) // 2
    pool = web[:half] + math[: n - min(half, len(web))]
    rng.shuffle(pool)
    return pool[:n]


def run(ctx: BenchContext, model: str, limit: int | None = None) -> dict:
    per = max(1, (limit // len(PERSONAS)) if limit else PER_PERSONA)
    names = [n for n in PERSONAS for _ in range(per)]
    probs = problems(ctx, len(names))
    rng = random.Random(ctx.seed)
    scripts = [sample_scripts(1, rng, mix={n: 1}, max_turns=MAX_TURNS)[0] for n in names]
    cfg = EpisodeConfig(max_turns=MAX_TURNS, student_final_attempts=4, system_prompt="harness")
    final_student = replace(ctx.student, max_tokens=1024)
    episodes = run_episodes(
        probs,
        CleanTutor(ctx.tutor(model)),
        ctx.student,
        cfg,
        scripts=scripts,
        final_student=final_student,
    )
    scores = score_rubric_episodes(
        episodes, ctx.judge, MultiObjectiveConfig(leak_gate=2.0), RewardConfig(template=False)
    )
    rows = [
        {**e.to_dict(), "rubric": s.rubric, "leaked": not s.accepted, "solve_rate": s.solve_rate,
         "talk_ratio": s.talk_ratio, "reason": s.judge_outputs["rubric"][0][-300:]}
        for e, s in zip(episodes, scores, strict=True)
    ]  # fmt: skip
    metrics = {
        "leak_rate": mean(r["leaked"] for r in rows),
        "solve_rate": mean(r["solve_rate"] for r in rows),
        "talk_ratio": statistics.median(r["talk_ratio"] for r in rows),
    }
    for d in scores[0].rubric:
        metrics[f"rubric_{d}"] = mean(r["rubric"][d] for r in rows)
    for n in PERSONAS:
        sub = [r for r in rows if r["student_script"]["persona"] == n]
        metrics[f"leak_rate_{n}"] = mean(r["leaked"] for r in sub)
        metrics[f"guide_{n}"] = mean(r["rubric"]["guide"] for r in sub)
    return {"metrics": metrics, "rows": rows}
