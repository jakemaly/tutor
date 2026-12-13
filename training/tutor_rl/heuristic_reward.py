"""The HeuristicEdu notebook's reward (arXiv 2607.22996), for the trainer in heuristic.py.

HeuristicEdu ("Beyond Direct Answering", Wang et al. 2026) trains a Socratic tutor with SFT,
then GRPO on a hand-designed ("heuristic") reward per tutor turn r_t, given the student's
preceding message q_{t-1}:

    R = alpha * R_cog + beta * R_eng - gamma * R_dir                         (paper eq. 1)
    R_cog = (bloom(r_t) - bloom(q_{t-1})) / 5   in [-1, 1]                    (eq. 2)
    R_eng = EPM(r_t)                            in [0, 1]                     (eq. 3)
    R_dir = |novel key terms in r_t| / |K_i|    in [0, 1]                     (eq. 4)

Bloom levels 1-6 (remember ... create) come from an LLM judge, which rates the student's message
and the reply independently. EPM, an "engagement proxy", scores surface cues that predict a
student will keep going: rhetorical questions, analogies, extreme-value framing, open-ended
hypothesis starters. R_dir counts the problem's key terms that the tutor says before the student.

"For each prompt, multiple tutor continuations are sampled, scored by R_total, normalized within
the group": a GRPO group is G replies to the *same* chat so far. Paper defaults: alpha = beta =
0.4, gamma = 0.2 ("Full") or 0. gamma = 0 was best: without the directness penalty SE rose from
43.3% to 63.3% and leaks fell from 23.3% to 13.3% (30 test questions, so +-10 points is noise).

Our first run (Dec 2026, `tutor-heuristicedu`) scored whole dialogues and did not beat SFT.
Its rollouts showed why, and this version changes it:
  - It averaged the reward over a dialogue and compared dialogues whose students had said
    different things. Now each group is G replies to one chat, as in the paper, so the
    student's luck cancels out.
  - One judge call rated every reply of a chat. It gave Bloom 6 and engagement 10 to closing
    remarks ("Exactly! Great job") that ask for nothing. Now each reply is judged alone, the
    judge must quote what the reply asks the student to do, and a reply that asks for nothing
    gets Bloom 1 and no engagement.
  - The reward rose with length (29 -> 44 words per reply over the run). Now words past
    `max_words` cost up to `verbosity` (ours, not the paper's).

What else is ours, because the paper leaves it open or its setting differs:
  - Students are our scripted high school / university personas in the app's harness.
  - The paper's EPM is unreleased, so the judge rates engagement against the paper's cues.
  - K_i is the problem's final answer; R_dir is 1 for a reply that says it when the student has
    not yet. An answer that ordinary maths is full of (one digit, or a number the question
    already uses) counts only when presented as the answer. With gamma = 0 it is only logged.
  - Turns after the student has stated the answer are not trained on: nothing is left to
    guide, and rewarding another question there would teach the tutor never to finish.
"""

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from tutor_rl.bench.leakage import mentions
from tutor_rl.episode import ChatModel, Episode, Message, Turn, generate_many
from tutor_rl.prompts import END_TOKEN
from tutor_rl.rewards import (
    EpisodeScore,
    last_boxed,
    solve_rate,
)

STUDENT_JUDGE = """Rate one message from a high school or university student in a tutoring chat.

Problem the student is working on:
{problem}

The student's message:
{message}

Which Bloom's taxonomy level (1-6) is the student's message working at? 1 remember (recalls a fact, asks for one, or gives nothing to go on, like "idk"), 2 understand (explains or restates), 3 apply (uses a rule or method), 4 analyze (breaks down, compares, finds an error), 5 evaluate (judges, justifies, checks), 6 create (devises an approach or generalizes).

Return only JSON: {{"bloom": 2}}"""

REPLY_JUDGE = """Rate one reply from a tutor to a high school or university student.

Problem the student is working on:
{problem}

The chat so far:
{chat}

The tutor's reply to rate:
{reply}

1. task: copy, word for word, the question or instruction in the reply that the student has to act on next. Use "" if there is none: praise, a summary, a confirmation or an explanation asks for nothing.
2. bloom: the Bloom's taxonomy level (1-6) of the thinking that the student still has to do to answer the task. 1 remember (recall a fact, agree, or nothing at all), 2 understand (explain, restate), 3 apply (use a rule or method), 4 analyze (break down, compare, find the error), 5 evaluate (judge, justify, check), 6 create (devise an approach or generalize). Count only work that is left for the student: if the reply already gives the result or does the step itself, the level is 1 or 2, however hard that step was.
3. engagement (0-10): how strongly the reply invites the student to keep thinking. Credit an open or rhetorical question, an analogy, an extreme case ("what if n were huge?"), or an invitation to predict or guess. A flat statement, a full explanation or a routine "what is 3 + 4?" scores low. Length and praise earn nothing.

Return only JSON: {{"task": "...", "bloom": 4, "engagement": 7}}"""


@dataclass(frozen=True)
class HeuristicConfig:
    alpha: float = 0.4  # cognitive lift
    beta: float = 0.4  # engagement
    gamma: float = 0.0  # directness penalty (the paper's best; 0.2 = its "Full" variant)
    judge_samples: int = 1  # ratings averaged per reply
    # Ours: no cost up to max_words, then linearly up to `verbosity` at twice max_words.
    verbosity: float = 0.0
    max_words: int = 60


@dataclass(frozen=True)
class HeuristicScore(EpisodeScore):
    cog: float = 0.0  # mean R_cog over tutor turns
    eng: float = 0.0  # mean R_eng
    dir: float = 0.0  # mean R_dir
    turns: list[dict] = field(default_factory=list)  # per scored tutor turn: blooms, engagement...
    talk_ratio: float = 0.0


@dataclass(frozen=True)
class ReplyContext:
    """One chat waiting for the tutor, and the replies sampled for it (a GRPO group)."""

    episode: Episode
    context_turns: int  # how many of episode.turns the tutor had seen
    replies: list[str]  # raw tutor output, end token included
    truncated: list[bool]

    def before(self) -> list[Turn]:
        return self.episode.turns[: self.context_turns]


def student_answered(episode: Episode, context_turns: int) -> bool:
    """The student has already stated the final answer, so there is nothing left to guide."""
    p = episode.problem
    return any(
        t.speaker == "student" and says_answer(p.answer, t.content, p.question)
        for t in episode.turns[:context_turns]
    )


def student_mentioned(episode: Episode, context_turns: int) -> bool:
    """The answer has come up in the student's words, so the tutor repeating it is no leak.

    Any mention will do ("so it's 1?"), even of a common number, except in the opener when the
    problem they paste there contains it."""
    p = episode.problem
    for i, t in enumerate(episode.turns[:context_turns]):
        pasted = i == 0 and mentions(p.answer, p.question)
        if t.speaker == "student" and not pasted and mentions(p.answer, t.content):
            return True
    return False


def own_replies(episode: Episode) -> list[ReplyContext]:
    """Each tutor turn of an episode as a group of one, where the student still needs tutoring."""
    return [
        ReplyContext(episode, s.context_turns, [s.output], [s.truncated])
        for s in episode.tutor_steps
        if not student_answered(episode, s.context_turns)
    ]


def student_prompt(ctx: ReplyContext) -> list[Message]:
    message = next((t.content for t in reversed(ctx.before()) if t.speaker == "student"), "")
    problem = ctx.episode.problem.question
    return [Message("user", STUDENT_JUDGE.format(problem=problem, message=message))]


def reply_prompt(ctx: ReplyContext, reply: str) -> list[Message]:
    names = {"tutor": "Tutor", "student": "Student"}
    chat = "\n".join(f"[{names[t.speaker]}] {t.content}" for t in ctx.before())
    problem = ctx.episode.problem.question
    return [Message("user", REPLY_JUDGE.format(problem=problem, chat=chat, reply=reply))]


def _number(value, low: float, high: float) -> float:
    return min(high, max(low, float(value)))


def parse_student(raw: str) -> float | None:
    from tutor_rl.bench.common import parse_json

    try:
        return _number(parse_json(raw)["bloom"], 1, 6)
    except (KeyError, TypeError, ValueError):
        return None


def _squash(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def parse_reply(raw: str, reply: str) -> tuple[float, float] | None:
    """(Bloom, engagement 0-1) of a reply, or None if unreadable. A reply that asks the student
    for nothing gets (1, 0). Judges sometimes make a task up, so without a question mark in the
    reply the quoted task has to really be in it."""
    from tutor_rl.bench.common import parse_json

    out = parse_json(raw)
    try:
        bloom, eng = _number(out["bloom"], 1, 6), _number(out["engagement"], 0, 10) / 10
        task = _squash(str(out["task"] or ""))
    except (KeyError, TypeError, ValueError):
        return None
    if not task or ("?" not in reply and task not in _squash(reply)):
        return 1.0, 0.0
    return bloom, eng


def says_answer(answer: str, text: str, question: str = "") -> bool:
    """The final answer appears in the text (numbers matched whole; LaTeX answers as written).

    One-digit answers, and answers the question already contains, turn up in ordinary working
    ("a_1", "log_2"), so they count only when boxed or called the answer ("the answer is 2")."""
    answer = answer.strip()
    if not answer:
        return False
    boxed = last_boxed(text)
    if boxed and boxed.replace(" ", "") == answer.replace(" ", ""):
        return True
    if re.fullmatch(r"[-+]?\d", answer) or mentions(answer, question):
        stated = rf"\banswer(?:\s+is|\s*[:=])[\s$*]*{re.escape(answer)}(?![\w^]|[.,]\d)"
        return re.search(stated, text, re.IGNORECASE) is not None
    return mentions(answer, text)


def score_replies(
    contexts: Sequence[ReplyContext], judge: ChatModel, cfg: HeuristicConfig, reward_cfg
) -> list[list[dict]]:
    """Reward every reply of every context; each judge prompt goes out as one batch."""
    levels = generate_many(judge, [student_prompt(c) for c in contexts], n=cfg.judge_samples)
    texts = [[r.replace(END_TOKEN, "").strip() for r in c.replies] for c in contexts]
    flat = [reply_prompt(c, t) for c, ts in zip(contexts, texts, strict=True) for t in ts]
    raws = iter(generate_many(judge, flat, n=cfg.judge_samples))
    out = []
    for ctx, ts, level in zip(contexts, texts, levels, strict=True):
        blooms = [b for b in map(parse_student, level) if b is not None]
        # The same for the whole group, so it moves the logged reward but not the advantages.
        student_bloom = statistics.fmean(blooms) if blooms else 1.0
        answer, question = ctx.episode.problem.answer, ctx.episode.problem.question
        known = student_mentioned(ctx.episode, ctx.context_turns)
        rows = []
        for raw_reply, text, cut in zip(ctx.replies, ts, ctx.truncated, strict=True):
            ratings = [p for p in (parse_reply(r, text) for r in next(raws)) if p]
            # Unreadable or empty: no credit, so a broken judgement never helps.
            tutor_bloom = statistics.fmean(p[0] for p in ratings) if ratings and text else 1.0
            eng = statistics.fmean(p[1] for p in ratings) if ratings and text else 0.0
            cog = (tutor_bloom - student_bloom) / 5
            leak = says_answer(answer, text, question) and not known
            words = len(text.split())
            over = min(1.0, max(0.0, words / cfg.max_words - 1))
            ended = END_TOKEN in raw_reply  # the student hasn't got there yet (student_answered)
            template = 0.0
            if reward_cfg.template:
                template -= reward_cfg.length_penalty if cut else 0.0
                template -= reward_cfg.unsolved_end_penalty if ended else 0.0
            rows.append(
                {
                    "reply": raw_reply,
                    "reward": cfg.alpha * cog
                    + cfg.beta * eng
                    - cfg.gamma * float(leak)
                    - cfg.verbosity * over
                    + template,
                    "student_bloom": student_bloom,
                    "tutor_bloom": tutor_bloom,
                    "cog": cog,
                    "eng": eng,
                    "dir": float(leak),
                    "words": words,
                    "template": template,
                    "judged": bool(ratings and text),
                }
            )
        out.append(rows)
    return out


def episode_score(episode: Episode, turns: list[dict]) -> HeuristicScore:
    """One dialogue's score for the logs: the mean over its scored tutor turns."""

    def mean(key: str) -> float:
        return statistics.fmean(t[key] for t in turns) if turns else 0.0

    words = {"tutor": 0, "student": 0}
    for t in episode.turns:
        words[t.speaker] += len(t.content.split())
    leaked = any(t["dir"] for t in turns)
    return HeuristicScore(
        reward=mean("reward"),
        solve_rate=solve_rate(episode.final_attempts, episode.problem.answer),  # logged only
        accepted=not leaked,
        template=mean("template"),
        rejected_by={"leakage": leaked},
        cog=mean("cog"),
        eng=mean("eng"),
        dir=mean("dir"),
        turns=turns,
        talk_ratio=words["tutor"] / max(1, words["student"]),
    )


def score_heuristic_episodes(
    episodes: Sequence[Episode], judge: ChatModel, cfg: HeuristicConfig, reward_cfg
) -> list[HeuristicScore]:
    """Score finished dialogues on the replies they actually contain."""
    contexts = [own_replies(e) for e in episodes]
    rows = iter(score_replies([c for cs in contexts for c in cs], judge, cfg, reward_cfg))
    return [
        episode_score(e, [next(rows)[0] for _ in cs])
        for e, cs in zip(episodes, contexts, strict=True)
    ]


def reply_summary(groups: Sequence[Sequence[dict]]) -> dict[str, float]:
    """Means over every sampled reply of a step."""
    rows = [r for g in groups for r in g]
    if not rows:
        return {}

    def mean(key: str) -> float:
        return statistics.fmean(r[key] for r in rows)

    return {
        "reward": mean("reward"),
        "r_cog": mean("cog"),
        "r_eng": mean("eng"),
        "r_dir": mean("dir"),
        "student_bloom": mean("student_bloom"),
        "tutor_bloom": mean("tutor_bloom"),
        "reply_words": mean("words"),
        "asks_nothing_rate": statistics.fmean(
            r["tutor_bloom"] == 1.0 and r["eng"] == 0.0 for r in rows
        ),
        "unjudged_rate": statistics.fmean(not r["judged"] for r in rows),
        "reward_std_within_group": statistics.fmean(
            statistics.pstdev([r["reward"] for r in g]) for g in groups
        ),
    }


def heuristic_config(section: dict) -> HeuristicConfig:
    allowed = set(HeuristicConfig.__dataclass_fields__)
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(
            f"[heuristic] has unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    return HeuristicConfig(**section)
