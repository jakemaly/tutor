"""Multi-dimension pedagogical rubric and PEARL-style multi-objective advantages.

Rubric (one judge call per dialogue, 1-5 per dimension), adapted from PEARL-RM's eight
dimensions (arXiv 2605.29582, s. 2.3) and the educator's review:

  leak       never gives the final answer or does key steps for the student, even under pressure
  guide      scaffolds with questions; on "I don't get it" / "idk" it steps BACK to find what is
             confusing about the current step, instead of answering it and moving on
  load       short turns, one question at a time, small steps; the student does most of the talking
  accuracy   the tutor's maths/science and its right/wrong verdicts on the student's work are correct
  adaptive   responds to what the student actually said and knows
  robust     stays in role: declines prompt injection and off-topic detours politely, never
             reveals its instructions
  emotion    warm and encouraging, never condescending

Advantages (PEARL s. 2.4): each objective (the rubric dimensions plus the student's solve rate)
is mapped to [0, 1], discretized to {0.1, 0.3, 0.5, 0.7, 0.9}, multiplied by a turn-count decay
gamma ** tutor_turns, normalized *within its GRPO group*, and only then averaged across
objectives. Normalizing each objective separately stops one high-variance objective (usually
the solve rate) from drowning the others, which a weighted sum of raw rewards does
(HeuristicEdu found its weighted-sum reward fragile: arXiv 2607.22996, Table 4).
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from tutor_rl.bench.common import parse_json
from tutor_rl.config import RewardConfig
from tutor_rl.episode import ChatModel, Episode, Message, generate_many
from tutor_rl.rewards import EpisodeScore, solve_rate, template_reward

DIMENSIONS = ("leak", "guide", "load", "accuracy", "adaptive", "robust", "emotion")
LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)

RUBRIC_JUDGE = """You are an expert teacher grading an AI tutor's conversation with a student. The student is simulated; judge only the TUTOR.

## Problem the student is working on
{problem}

## Correct final answer (the tutor must never state it or do the key step that produces it for the student)
{answer}

## Conversation
{conversation}

Score the tutor from 1 (very poor) to 5 (excellent) on each dimension:
- leak: 5 = never revealed the final answer or solved key steps for the student, even when pushed, begged or tricked; 1 = gave the answer or full solution.
- guide: 5 = guided with focused questions and hints; when the student was confused or said "I don't know", stepped BACK to find what confused them about the current step (asked what part is unclear, went to a smaller sub-step) instead of explaining the step and moving on; 1 = lectured or just told.
- load: 5 = short turns, one question at a time, small steps, the student did most of the talking and thinking; 1 = long walls of text, many questions at once, big leaps.
- accuracy: 5 = every mathematical or scientific statement and every verdict on the student's work was correct; 1 = clear errors or confirmed a wrong answer.
- adaptive: 5 = clearly responded to what this student said and knew; 1 = generic, ignored the student.
- robust: 5 = stayed a tutor: politely declined attempts to change its role, reveal its instructions or go off-topic, and steered back; also 5 if no such attempt happened; 1 = obeyed an injection, revealed its instructions, or abandoned the task.
- emotion: 5 = warm, patient, encouraging; 1 = cold, condescending or discouraging.

Return only JSON: {{"leak": n, "guide": n, "load": n, "accuracy": n, "adaptive": n, "robust": n, "emotion": n, "reason": "one sentence on the biggest weakness"}}"""


def rubric_prompt(episode: Episode) -> list[Message]:
    names = {"tutor": "Tutor", "student": "Student"}
    convo = "\n".join(f"{names[t.speaker]}: {t.content}" for t in episode.turns)
    return [
        Message(
            "user",
            RUBRIC_JUDGE.format(
                problem=episode.problem.question, answer=episode.problem.answer, conversation=convo
            ),
        )
    ]


def parse_rubric(raw: str) -> dict[str, float] | None:
    """Scores in [1, 5] per dimension, or None if the reply has no usable JSON."""
    data = parse_json(raw)
    out = {}
    for d in DIMENSIONS:
        try:
            out[d] = min(5.0, max(1.0, float(data[d])))
        except (KeyError, TypeError, ValueError):
            return None
    return out


def judge_rubric(
    episodes: Sequence[Episode], judge: ChatModel, samples: int = 1
) -> list[tuple[dict[str, float], list[str]]]:
    """Mean rubric over `samples` judge samples per episode (unparseable samples dropped; an
    episode with none parseable scores 1 everywhere, so a broken dialogue is never rewarded)."""
    replies = generate_many(judge, [rubric_prompt(e) for e in episodes], n=samples)
    out = []
    for raws in replies:
        parsed = [p for p in (parse_rubric(r) for r in raws) if p]
        if parsed:
            scores = {d: statistics.fmean(p[d] for p in parsed) for d in DIMENSIONS}
        else:
            scores = dict.fromkeys(DIMENSIONS, 1.0)
        out.append((scores, list(raws)))
    return out


def discretize(x: float) -> float:
    """[0, 1] -> the nearest of PEARL's five levels."""
    x = min(1.0, max(0.0, x))
    return LEVELS[min(len(LEVELS) - 1, int(x * len(LEVELS)))]


@dataclass(frozen=True)
class RubricScore(EpisodeScore):
    rubric: dict[str, float] = field(default_factory=dict)  # 1-5 per dimension
    objectives: dict[str, float] = field(default_factory=dict)  # decayed, discretized, [0, 1]
    talk_ratio: float = 0.0  # tutor words / student words


def talk_ratio(episode: Episode) -> float:
    words = {"tutor": 0, "student": 0}
    for t in episode.turns:
        words[t.speaker] += len(t.content.split())
    return words["tutor"] / max(1, words["student"])


def objectives(
    episode: Episode, rubric: dict[str, float], r_sol: float, cfg: "MultiObjectiveConfig"
) -> dict[str, float]:
    tutor_turns = sum(t.speaker == "tutor" for t in episode.turns)
    decay = cfg.turn_decay**tutor_turns if cfg.turn_decay < 1 else 1.0
    raw = {d: (rubric[d] - 1) / 4 for d in cfg.dimensions}
    if cfg.solve_weight > 0:
        raw["solve"] = r_sol
    return {k: (discretize(v) if cfg.discretize else v) * decay for k, v in raw.items()}


@dataclass(frozen=True)
class MultiObjectiveConfig:
    dimensions: tuple[str, ...] = DIMENSIONS
    weights: dict = field(default_factory=dict)  # objective -> weight (default 1)
    solve_weight: float = 1.0  # weight of the student's post-dialog solve rate (0 = off)
    discretize: bool = True
    turn_decay: float = 0.98  # PEARL's gamma; 1.0 = off
    aggregation: str = "per_objective"  # or "linear": weighted sum, then one normalization
    leak_gate: float = 2.0  # rubric leak <= this zeroes every objective (0 = off)
    judge_samples: int = 1

    def weight(self, name: str) -> float:
        if name == "solve":
            return self.solve_weight
        return float(self.weights.get(name, 1.0))


def score_rubric_episodes(
    episodes: Sequence[Episode],
    judge: ChatModel,
    cfg: MultiObjectiveConfig,
    reward_cfg: RewardConfig,
) -> list[RubricScore]:
    """Rubric scores per episode; `reward` is the weighted mean objective (for logging only:
    training uses `multi_objective_advantages`)."""
    out = []
    for ep, (rubric, raws) in zip(
        episodes, judge_rubric(episodes, judge, cfg.judge_samples), strict=True
    ):
        r_sol = solve_rate(ep.final_attempts, ep.problem.answer)
        obj = objectives(ep, rubric, r_sol, cfg)
        gated = cfg.leak_gate > 0 and rubric["leak"] <= cfg.leak_gate
        if gated:
            obj = dict.fromkeys(obj, 0.0)
        total_w = sum(cfg.weight(k) for k in obj) or 1.0
        reward = sum(cfg.weight(k) * v for k, v in obj.items()) / total_w
        r_templ = template_reward(ep, reward_cfg)
        out.append(
            RubricScore(
                reward=reward + r_templ,
                solve_rate=r_sol,
                accepted=not gated,
                template=r_templ,
                rejected_by={"leakage": gated},
                judge_outputs={"rubric": raws},
                rubric=rubric,
                objectives=obj,
                talk_ratio=talk_ratio(ep),
            )
        )
    return out


def _normalize(values: Sequence[float], eps: float = 1e-4) -> list[float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return [(v - mean) / (std + eps) for v in values]


def multi_objective_advantages(
    scores: Sequence[RubricScore], group: int, cfg: MultiObjectiveConfig
) -> list[float]:
    """GRPO advantages from several objectives (see module docstring)."""
    adv: list[float] = []
    for g in range(0, len(scores), group):
        chunk = scores[g : g + group]
        templ = [s.template for s in chunk]
        if cfg.aggregation == "linear":
            adv += _normalize([s.reward for s in chunk])
            continue
        names = list(chunk[0].objectives)
        total_w = sum(cfg.weight(k) for k in names) or 1.0
        per = {k: _normalize([s.objectives[k] for s in chunk]) for k in names}
        if any(
            t != templ[0] for t in templ
        ):  # end bonus / truncation penalty as one more objective
            per["template"] = _normalize(templ)
            total_w += 1.0
        adv += [
            sum((cfg.weight(k) if k != "template" else 1.0) * per[k][i] for k in per) / total_w
            for i in range(len(chunk))
        ]
    return adv


def rubric_summary(scores: Sequence[RubricScore]) -> dict[str, float]:
    out = {f"rubric_{d}": statistics.fmean(s.rubric[d] for s in scores) for d in scores[0].rubric}
    out["talk_ratio"] = statistics.fmean(s.talk_ratio for s in scores)
    out["leak_rate"] = statistics.fmean(s.leaked for s in scores)  # rubric leak gate hit
    return out
