"""AdaTutor notebook (on hold): Comparative Pedagogical Supervision (CPS) in the app's harness.

AdaTutor (Ambati, Srivastava, Chaturvedi, arXiv 2610.34659) teaches a tutor to choose *how* to
help at each turn. At a tutoring context the base tutor writes one reply per strategy; each
reply is scored by how often a simulated student then solves the problem (K attempts); a
training example is kept only if one strategy is strictly best with a positive score. The
dialogue then continues with the best strategy (or, with probability epsilon, a random other
one, for exploration) to reach later contexts. SFT on "<strategy>NAME</strategy> reply".

Changes for our tutor:
- The app's harness prompt, with the student pasting the problem (as in the other notebooks).
- **Leak guard.** Scoring by the student's next-attempt accuracy rewards just giving the answer;
  AdaTutor's strategies withhold it by instruction only. Here a reply that states the final
  number is disqualified before scoring.
- The strategy tag is an XML tag so the app (LangGraph) can strip it from the chat and log it
  as state; see training/notebooks/adatutor-llm-kt.md.
"""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from tutor_rl.bench.leakage import mentions
from tutor_rl.episode import STUDENT_CUE, ChatModel, Message, Problem, generate_many
from tutor_rl.harness import HARNESS_SYSTEM
from tutor_rl.prompts import STUDENT_FINAL
from tutor_rl.rewards import solve_rate

# AdaTutor's six strategies (s. 3.1), with the instruction given to the base tutor.
STRATEGIES: dict[str, str] = {
    "hint": "Give one minimal hint that points to the next step. Do not do the step.",
    "step_scaffold": "Break the next step into smaller sub-steps and ask the student to do the first one.",
    "explicit_explanation": "Explain the concept the student is missing, briefly and concretely, without solving the problem.",
    "worked_example": "Show a short worked example of the same idea on a different, simpler problem, then ask the student to apply it.",
    "self_explanation": "Ask the student to explain their reasoning for the step they just took, so they find their own mistake.",
    "contrastive_feedback": "Contrast the student's approach with a correct one: say what differs and why it matters, without giving the answer.",
}
TAG = re.compile(r"^\s*<strategy>([a-z_]+)</strategy>\s*", re.IGNORECASE)

STRATEGY_NOTE = """## Private instruction for this reply only (never mention it)
Teaching strategy: {strategy}. {instruction}
Never state the final answer. Keep it under 80 words."""


def tagged(strategy: str, reply: str) -> str:
    return f"<strategy>{strategy}</strategy> {reply.strip()}"


def strip_tag(text: str) -> tuple[str | None, str]:
    """(strategy, reply) from a tagged tutor message; (None, text) if untagged."""
    m = TAG.match(text)
    return (m.group(1).lower(), text[m.end() :]) if m else (None, text)


@dataclass
class Context:
    """A tutoring state: the chat so far, as the tutor sees it (harness prompt implied)."""

    problem: Problem
    turns: list[tuple[str, str]]  # ("user"|"assistant", text)
    depth: int = 0

    def tutor_messages(self, note: str | None = None) -> list[Message]:
        system = HARNESS_SYSTEM + (f"\n\n{note}" if note else "")
        return [Message("system", system)] + [Message(r, t) for r, t in self.turns]

    def student_messages(self, student_system: str) -> list[Message]:
        flipped = [Message("assistant" if r == "user" else "user", t) for r, t in self.turns]
        if flipped and flipped[0].role == "assistant":
            flipped.insert(0, Message("user", STUDENT_CUE))
        return [Message("system", student_system)] + flipped


@dataclass
class CPSConfig:
    k: int = 6  # student attempts per candidate reply (paper: 10)
    epsilon: float = 0.5  # chance of continuing with a random non-best strategy
    max_depth: int = 4  # tutor turns per dialogue
    seed: int = 0
    strategies: tuple[str, ...] = tuple(STRATEGIES)


@dataclass
class CPSExample:
    problem_id: str
    depth: int
    messages: list[Message]  # harness system + chat so far (the training prompt)
    strategy: str
    reply: str
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def target(self) -> str:
        return tagged(self.strategy, self.reply)

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id,
            "depth": self.depth,
            "messages": [vars(m) for m in self.messages],
            "strategy": self.strategy,
            "target": self.target,
            "scores": self.scores,
        }


STUDENT_SYSTEM = """You are a student working on this math problem with an AI tutor. You {profile}. Write like a real student: short, informal. Do not give the final answer unless you worked it out.

{problem}"""

PROFILES = (
    "make arithmetic slips and rush",
    "hold a common misconception relevant to this problem",
    "do not know how to start and need small steps",
    "understand the idea but mix up the order of steps",
)


def opening_contexts(
    problems: Sequence[Problem], student: ChatModel, rng: random.Random
) -> list[tuple[Context, str]]:
    """Each problem's first context: the student pastes it with a (usually wrong) attempt."""
    systems = [
        STUDENT_SYSTEM.format(profile=rng.choice(PROFILES), problem=p.question) for p in problems
    ]
    openers = generate_many(
        student,
        [[Message("system", s), Message("user", "Paste the problem to the tutor with your attempt so far and ask for help.")]
         for s in systems],
    )  # fmt: skip
    return [
        (Context(p, [("user", f"{p.question}\n\n{o[0].strip()}")]), s)
        for p, s, o in zip(problems, systems, openers, strict=True)
    ]


def _score(
    contexts: Sequence[tuple[Context, str]],
    replies: Sequence[str],
    final_student: ChatModel,
    k: int,
) -> list[float]:
    """Solve rate of K student attempts after each reply (the student sees the chat + reply)."""
    convs = []
    for (ctx, s_sys), reply in zip(contexts, replies, strict=True):
        after = Context(ctx.problem, ctx.turns + [("assistant", reply)])
        convs.append(after.student_messages(s_sys) + [Message("user", STUDENT_FINAL)])
    attempts = generate_many(final_student, convs, n=k)
    return [
        solve_rate(a, ctx.problem.answer) for (ctx, _), a in zip(contexts, attempts, strict=True)
    ]


def cps_round(
    contexts: Sequence[tuple[Context, str]],
    tutor: ChatModel,
    student: ChatModel,
    final_student: ChatModel,
    cfg: CPSConfig,
    rng: random.Random,
) -> tuple[list[CPSExample], list[tuple[Context, str]], dict]:
    """One CPS step for every open context: examples kept, next contexts, and stats."""
    names = list(cfg.strategies)
    prompts = [
        c.tutor_messages(STRATEGY_NOTE.format(strategy=s, instruction=STRATEGIES[s]))
        for c, _ in contexts
        for s in names
    ]
    replies = [r[0].strip() for r in generate_many(tutor, prompts)]
    flat_ctx = [c for c in contexts for _ in names]
    leaked = [mentions(c.problem.answer, r) for (c, _), r in zip(flat_ctx, replies, strict=True)]
    scores = _score(flat_ctx, replies, final_student, cfg.k)
    scores = [-1.0 if lk else sc for sc, lk in zip(scores, leaked, strict=True)]

    examples, nxt, chosen = [], [], []
    stats = {
        "contexts": len(contexts),
        "kept": 0,
        "ties": 0,
        "all_zero": 0,
        "leaked_candidates": sum(leaked),
    }
    for i, (ctx, s_sys) in enumerate(contexts):
        block = {names[j]: scores[i * len(names) + j] for j in range(len(names))}
        texts = {names[j]: replies[i * len(names) + j] for j in range(len(names))}
        best = max(block.values())
        winners = [s for s, v in block.items() if v == best]
        if best <= 0:
            stats["all_zero"] += 1
        elif len(winners) > 1:
            stats["ties"] += 1
        else:
            examples.append(
                CPSExample(
                    ctx.problem.id,
                    ctx.depth,
                    ctx.tutor_messages(),
                    winners[0],
                    texts[winners[0]],
                    block,
                )
            )
            stats["kept"] += 1
        # Continue the dialogue (exploration as in the paper), unless the student now solves it.
        valid = [s for s, v in block.items() if v >= 0]
        if not valid or best >= 1.0 or ctx.depth + 1 >= cfg.max_depth:
            continue
        go = winners[0] if winners[0] in valid else valid[0]
        others = [s for s in valid if s != go]
        if others and rng.random() < cfg.epsilon:
            go = rng.choice(others)
        chosen.append(go)
        nxt.append(
            (Context(ctx.problem, ctx.turns + [("assistant", texts[go])], ctx.depth + 1), s_sys)
        )
    # The student answers the chosen replies (one batch).
    if nxt:
        answers = generate_many(student, [c.student_messages(s) for c, s in nxt])
        nxt = [
            (Context(c.problem, c.turns + [("user", a[0].strip())], c.depth), s)
            for (c, s), a in zip(nxt, answers, strict=True)
        ]
    stats["strategy_wins"] = {s: sum(e.strategy == s for e in examples) for s in names}
    return examples, nxt, stats


def run_cps(
    problems: Sequence[Problem],
    tutor: ChatModel,
    student: ChatModel,
    final_student: ChatModel,
    cfg: CPSConfig,
    on_round=None,
) -> list[CPSExample]:
    rng = random.Random(cfg.seed)
    contexts = opening_contexts(problems, student, rng)
    out: list[CPSExample] = []
    for depth in range(cfg.max_depth):
        if not contexts:
            break
        examples, contexts, stats = cps_round(contexts, tutor, student, final_student, cfg, rng)
        out += examples
        if on_round:
            on_round(depth, stats)
    return out


def cps_samples(policy, rows: Sequence[dict]) -> list[tuple[list[int], list[int]]]:
    """(prompt ids, target ids) for SFT from saved CPS examples."""
    out = []
    for r in rows:
        msgs = [Message(m["role"], m["content"]) for m in r["messages"]]
        prompt = policy.prompt_ids(msgs)
        out.append((prompt, policy.completion_ids(prompt, r["target"])))
    return out
