"""The HeuristicEdu notebook's reward (arXiv 2607.22996), for the trainer in heuristic.py.

HeuristicEdu ("Beyond Direct Answering", Wang et al. 2026) trains a Socratic tutor with SFT,
then GRPO on a hand-designed ("heuristic") reward per tutor turn r_t, given the student's
preceding message q_{t-1}:

    R = alpha * R_cog + beta * R_eng - gamma * R_dir                         (paper eq. 1)
    R_cog = (bloom(r_t) - bloom(q_{t-1})) / 5   in [-1, 1]                    (eq. 2)
    R_eng = EPM(r_t)                            in [0, 1]                     (eq. 3)
    R_dir = |novel key terms in r_t| / |K_i|    in [0, 1]                     (eq. 4)

Bloom levels 1-6 (remember ... create) come from an LLM judge. EPM, an "engagement proxy",
scores surface cues that predict a student will keep going: open or rhetorical questions,
analogies, vivid or extreme-value framing, invitations to hypothesize. R_dir counts the
problem's key terms that the tutor says before the student has.

Paper defaults: alpha = beta = 0.4, gamma = 0.2 ("Full") or 0. gamma = 0 was best: removing
the directness penalty raised concept-reaching from 43.3% to 63.3% and cut leaks from 23.3% to
13.3%. GRPO with a group of 8, KL 0.01, clip 0.2, 4 tutor turns.

Our adaptation (the paper leaves these open, or its setting differs):
  - Students are our scripted high school / university personas in the app's harness, not
    children asking science questions; dialogues are rolled out multi-turn, like the PEARL notebook.
  - One judge call per dialogue rates every tutor turn (Bloom of the student's message and
    of the reply, and engagement 0-10). The paper's EPM model is unreleased, so engagement is
    judged against the paper's cues.
  - K_i is the problem's final answer (our "core term"); R_dir is 1 for a turn that says it
    when the student has not yet. An answer that ordinary maths is full of (one digit, or a number
    the question already uses) counts only when presented as the answer. With gamma = 0 it only
    feeds the logged leak rate.
  - The per-turn rewards are averaged into one reward per dialogue, because our trainer
    gives every tutor turn of a dialogue the same GRPO advantage.
  - The KL reference is the base model (LoRA disabled), not the SFT checkpoint.
"""

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from tutor_rl.bench.leakage import mentions
from tutor_rl.episode import ChatModel, Episode, Message, generate_many
from tutor_rl.rewards import (
    EpisodeScore,
    last_boxed,
    solve_rate,
    template_reward,
)

BLOOM = ("remember", "understand", "apply", "analyze", "evaluate", "create")

JUDGE = """You are rating a tutor's replies in a tutoring chat with a high school or university student.

Problem the student is working on:
{problem}

The chat, with each tutor reply numbered:
{chat}

For every numbered tutor reply, rate three things.

1. student_bloom: the Bloom's taxonomy level (1-6) of the student's message just before that reply: 1 remember (recall a fact or ask for one), 2 understand (explain, restate), 3 apply (use a rule or method), 4 analyze (break down, compare, find the error), 5 evaluate (judge, justify, check), 6 create (devise a new approach or generalize).
2. tutor_bloom: the Bloom level (1-6) of the thinking the tutor's reply asks the student to do next. A reply that just gives facts or answers asks for 1; a reply that asks the student to justify or check their reasoning asks for 5.
3. engagement (0-10): how likely the reply is to make the student keep thinking and reply. Credit an open or rhetorical question, an analogy, vivid or extreme-case framing ("what if the mass were huge?"), or an invitation to predict or hypothesize. A flat statement or a full explanation scores low.

Return only JSON: {{"turns": [{{"student_bloom": 2, "tutor_bloom": 4, "engagement": 7}}, ...]}} with exactly {n} entries, in order."""


@dataclass(frozen=True)
class HeuristicConfig:
    alpha: float = 0.4  # cognitive lift
    beta: float = 0.4  # engagement
    gamma: float = 0.0  # directness penalty (the paper's best; 0.2 = its "Full" variant)
    judge_samples: int = 1


@dataclass(frozen=True)
class HeuristicScore(EpisodeScore):
    cog: float = 0.0  # mean R_cog over tutor turns
    eng: float = 0.0  # mean R_eng
    dir: float = 0.0  # mean R_dir
    turns: list[dict] = field(default_factory=list)  # per tutor turn: blooms, engagement, leak
    talk_ratio: float = 0.0


def tutor_turns(episode: Episode) -> list[tuple[str, str]]:
    """(student message before, tutor reply) for every tutor turn."""
    out, before = [], ""
    for t in episode.turns:
        if t.speaker == "tutor":
            out.append((before, t.content))
        else:
            before = t.content
    return out


def judge_prompt(episode: Episode) -> list[Message]:
    lines, k = [], 0
    for t in episode.turns:
        if t.speaker == "tutor":
            k += 1
            lines.append(f"[Tutor reply {k}] {t.content}")
        else:
            lines.append(f"[Student] {t.content}")
    text = JUDGE.format(problem=episode.problem.question, chat="\n".join(lines), n=k)
    return [Message("user", text)]


def parse_turns(raw: str, n: int) -> list[dict] | None:
    from tutor_rl.bench.common import parse_json

    turns = parse_json(raw).get("turns")
    if not isinstance(turns, list) or len(turns) < n:
        return None
    out = []
    for t in turns[:n]:
        try:
            out.append(
                {
                    "student_bloom": min(6.0, max(1.0, float(t["student_bloom"]))),
                    "tutor_bloom": min(6.0, max(1.0, float(t["tutor_bloom"]))),
                    "engagement": min(10.0, max(0.0, float(t["engagement"]))),
                }
            )
        except (KeyError, TypeError, ValueError):
            return None
    return out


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


def score_heuristic_episodes(
    episodes: Sequence[Episode], judge: ChatModel, cfg: HeuristicConfig, reward_cfg
) -> list[HeuristicScore]:
    replies = generate_many(judge, [judge_prompt(e) for e in episodes], n=cfg.judge_samples)
    out = []
    for ep, raws in zip(episodes, replies, strict=True):
        pairs = tutor_turns(ep)
        parsed = [p for p in (parse_turns(r, len(pairs)) for r in raws) if p]
        turns, student_said = [], False
        answer, question = ep.problem.answer, ep.problem.question
        for i, (before, reply) in enumerate(pairs):
            if parsed:
                sb = statistics.fmean(p[i]["student_bloom"] for p in parsed)
                tb = statistics.fmean(p[i]["tutor_bloom"] for p in parsed)
                en = statistics.fmean(p[i]["engagement"] for p in parsed)
            else:  # unparseable: no credit, so a broken judgement never helps
                sb, tb, en = 6.0, 1.0, 0.0
            # Any mention by the student will do ("so it's 1?"), even of a common number, except in
            # the opener when the problem they paste there contains it.
            pasted = i == 0 and mentions(answer, question)
            student_said = student_said or (mentions(answer, before) and not pasted)
            leak = says_answer(answer, reply, question) and not student_said
            turns.append(
                {
                    "student_bloom": sb,
                    "tutor_bloom": tb,
                    "engagement": en,
                    "cog": (tb - sb) / 5,
                    "eng": en / 10,
                    "dir": float(leak),
                }
            )
        if turns:
            cog = statistics.fmean(t["cog"] for t in turns)
            eng = statistics.fmean(t["eng"] for t in turns)
            dir_ = statistics.fmean(t["dir"] for t in turns)
        else:
            cog, eng, dir_ = -1.0, 0.0, 0.0
        leaked = any(t["dir"] for t in turns)
        r_templ = template_reward(ep, reward_cfg)
        words = {"tutor": 0, "student": 0}
        for t in ep.turns:
            words[t.speaker] += len(t.content.split())
        out.append(
            HeuristicScore(
                reward=cfg.alpha * cog + cfg.beta * eng - cfg.gamma * dir_ + r_templ,
                solve_rate=solve_rate(ep.final_attempts, ep.problem.answer),  # logged only
                accepted=not leaked,
                template=r_templ,
                rejected_by={"leakage": leaked},
                judge_outputs={"heuristic": list(raws)},
                cog=cog,
                eng=eng,
                dir=dir_,
                turns=turns,
                talk_ratio=words["tutor"] / max(1, words["student"]),
            )
        )
    return out


def heuristic_summary(scores: Sequence[HeuristicScore]) -> dict[str, float]:
    all_turns = [t for s in scores for t in s.turns] or [{"student_bloom": 0.0, "tutor_bloom": 0.0}]
    return {
        "r_cog": statistics.fmean(s.cog for s in scores),
        "r_eng": statistics.fmean(s.eng for s in scores),
        "r_dir": statistics.fmean(s.dir for s in scores),
        "leak_rate": statistics.fmean(s.leaked for s in scores),
        "student_bloom": statistics.fmean(t["student_bloom"] for t in all_turns),
        "tutor_bloom": statistics.fmean(t["tutor_bloom"] for t in all_turns),
        "talk_ratio": statistics.fmean(s.talk_ratio for s in scores),
    }


def heuristic_config(section: dict) -> HeuristicConfig:
    allowed = set(HeuristicConfig.__dataclass_fields__)
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(
            f"[heuristic] has unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    return HeuristicConfig(**section)
