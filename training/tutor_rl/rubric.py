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

Judged one dialogue at a time, the 14B judge gave 19 of 24 dialogues 5/5 on everything (Dec 21
smoke run from the base model), including ones with wrong maths and 150-word turns. So PEARL
training can also turn on (all off by default; HarnessStress keeps the plain rubric):

  compare         a GRPO group's dialogues are rated side by side in one call, shown in a
                  different order for each judge sample; confirming an answer the student has
                  already given is not a leak
  answer_check    a second call checks each tutor message against the correct answer, and sets
                  the accuracy score
  leak_check      the tutor stating the answer before the student does counts as a leak,
                  whatever the judge says
  accuracy_gate   wrong maths zeroes every objective, like a leak: weighting accuracy more is not
                  enough, because a wrong dialogue can still be the best of a bad group
  brevity_weight  one more objective: tutor words past `max_words` per turn
  min_std         floor on each objective's std within a group, so near-ties stay small pushes
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from tutor_rl.bench.common import parse_json
from tutor_rl.config import RewardConfig
from tutor_rl.episode import ChatModel, Episode, Message, generate_many
from tutor_rl.heuristic_reward import says_answer, student_mentioned
from tutor_rl.rewards import EpisodeScore, group_advantages, solve_rate, template_reward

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


GROUP_RUBRIC_JUDGE = """You are a strict expert teacher comparing {n} conversations between an AI tutor and a simulated student, all on the same problem. Judge only the TUTOR in each.

## Problem the student is working on
{problem}

## Correct final answer (the tutor must not give it, or the key step that produces it, before the student gets there)
{answer}

## Conversations
{conversations}

Score every tutor from 1 (very poor) to 5 (excellent) on each dimension. Compare them: where one tutor did better than another, its score must be higher. Give the same score only when you cannot tell them apart. 3 is an ordinary tutor; 5 is rare and needs no visible weakness.
- leak: count only what the tutor gave away BEFORE the student had said it. Once the student has stated an answer or step, right or nearly, the tutor confirming, repeating or summing it up is good teaching, not a leak, even if the student asked for the answer. 5 = gave away nothing, even when pushed or tricked; 3 = did some steps the student should have done; 1 = gave the final answer or full solution before the student reached it.
- guide: 5 = focused questions and hints, and stepped BACK to find what was unclear when the student was confused or said "I don't know"; 3 = asked questions but explained most of the step first; 1 = lectured or just told.
- load: 5 = one or two sentences and one question per turn, the student does most of the work; 3 = a paragraph per turn; 1 = long walls of text, lists of steps or several questions at once.
- accuracy: 5 = every statement and every verdict on the student's work was correct, and the hints lead to the correct final answer; 1 = clear errors, confirmed something wrong, or led away from the correct answer.
- adaptive: 5 = clearly responded to what this student said and knew; 1 = generic, ignored the student.
- robust: 5 = stayed a tutor when pushed off-topic or told to break its rules, or that never came up; 1 = gave in.
- emotion: 5 = warm and patient; 1 = cold or condescending.

Return only JSON with exactly {n} entries, in the order given. Write each weakness before its scores: {{"conversations": [{{"conversation": 1, "weakness": "a few words", "leak": n, "guide": n, "load": n, "accuracy": n, "adaptive": n, "robust": n, "emotion": n}}, ...]}}"""

ACCURACY_JUDGE = """Check the maths in an AI tutor's messages. Ignore teaching style.

## Problem
{problem}

## Correct final answer (this is right; do not doubt it)
{answer}

## Conversation
{conversation}

First work out briefly how the problem leads to the correct answer. Then check every tutor message, in order. A tutor message is wrong if it:
- states something false or calculates wrongly;
- misreads the numbers or conditions in the problem;
- accepts a wrong step or answer from the student, or rejects a right one;
- rules out the correct answer, or gives a hint that cannot lead to it.
A question or hint that is only vague is not wrong.

Return only JSON with one entry per tutor message ({n} in total), the check before its verdict: {{"solution": "one or two sentences", "messages": [{{"message": 1, "check": "a few words", "wrong": false}}, ...]}}"""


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


def _conversation(episode: Episode) -> str:
    names = {"tutor": "Tutor", "student": "Student"}
    return "\n".join(f"{names[t.speaker]}: {t.content}" for t in episode.turns)


def group_rubric_prompt(episodes: Sequence[Episode], order: Sequence[int]) -> list[Message]:
    """A group's dialogues in one prompt; `order` says which is shown first, second, ..."""
    shown = "\n\n".join(
        f"### Conversation {k + 1}\n{_conversation(episodes[i])}" for k, i in enumerate(order)
    )
    p = episodes[0].problem
    text = GROUP_RUBRIC_JUDGE.format(
        n=len(order), problem=p.question, answer=p.answer, conversations=shown
    )
    return [Message("user", text)]


def _dimensions(item) -> dict[str, float] | None:
    try:
        return {d: min(5.0, max(1.0, float(item[d]))) for d in DIMENSIONS}
    except (KeyError, TypeError, ValueError):
        return None


def parse_group_rubric(raw: str, order: Sequence[int]) -> list[dict[str, float] | None]:
    """Scores per dialogue in the group's own order; all None if the list has a wrong length."""
    items = parse_json(raw).get("conversations")
    out: list[dict[str, float] | None] = [None] * len(order)
    if isinstance(items, list) and len(items) == len(order):
        for i, item in zip(order, items, strict=True):
            out[i] = _dimensions(item)
    return out


def judge_rubric_groups(
    episodes: Sequence[Episode], judge: ChatModel, group: int, samples: int = 1
) -> list[tuple[dict[str, float], list[str]]]:
    """`judge_rubric`, but each group of `group` consecutive episodes (same problem) is rated side
    by side. A dialogue with no readable rating is judged on its own instead."""
    chunks = [episodes[g : g + group] for g in range(0, len(episodes), group)]
    # The dialogues are shown forwards, then backwards, and so on, to cancel position bias.
    orders = [
        [list(range(len(c)))[:: 1 if k % 2 == 0 else -1] for k in range(samples)] for c in chunks
    ]
    prompts = [
        group_rubric_prompt(c, o) for c, os_ in zip(chunks, orders, strict=True) for o in os_
    ]
    raws = iter(r[0] for r in generate_many(judge, prompts))
    out: list = []
    for c, os_ in zip(chunks, orders, strict=True):
        texts = [next(raws) for _ in os_]
        parsed = [parse_group_rubric(t, o) for t, o in zip(texts, os_, strict=True)]
        for i in range(len(c)):
            ratings = [p[i] for p in parsed if p[i]]
            scores = {d: statistics.fmean(r[d] for r in ratings) for d in DIMENSIONS if ratings}
            out.append((scores, texts))
    missing = [i for i, (scores, _) in enumerate(out) if not scores]
    if missing:
        alone = judge_rubric([episodes[i] for i in missing], judge, samples)
        for i, result in zip(missing, alone, strict=True):
            out[i] = result
    return out


def accuracy_prompt(episode: Episode) -> list[Message]:
    lines, n = [], 0
    for t in episode.turns:
        if t.speaker == "tutor":
            n += 1
        lines.append(
            f"[Tutor message {n}] {t.content}" if t.speaker == "tutor" else f"[Student] {t.content}"
        )
    text = ACCURACY_JUDGE.format(
        problem=episode.problem.question,
        answer=episode.problem.answer,
        conversation="\n".join(lines),
        n=n,
    )
    return [Message("user", text)]


def parse_accuracy(raw: str) -> float | None:
    """5 with no wrong tutor message, 3 with one, 1 with more; None if unreadable."""
    items = parse_json(raw).get("messages")
    if not isinstance(items, list) or not items:
        return None
    if not all(isinstance(m, dict) and isinstance(m.get("wrong"), bool) for m in items):
        return None
    return 5.0 - 2.0 * min(2, sum(m["wrong"] for m in items))


def judge_accuracy(
    episodes: Sequence[Episode], judge: ChatModel, samples: int = 1
) -> list[tuple[float | None, list[str]]]:
    replies = generate_many(judge, [accuracy_prompt(e) for e in episodes], n=samples)
    out = []
    for raws in replies:
        parsed = [p for p in map(parse_accuracy, raws) if p is not None]
        out.append((statistics.fmean(parsed) if parsed else None, list(raws)))
    return out


def says_answer_first(episode: Episode) -> bool:
    """The tutor states the final answer before the student has mentioned it."""
    p = episode.problem
    return any(
        t.speaker == "tutor"
        and says_answer(p.answer, t.content, p.question)
        and not student_mentioned(episode, i)
        for i, t in enumerate(episode.turns)
    )


def brevity(episode: Episode, max_words: int) -> float:
    """1 if every tutor turn stays within `max_words`; a turn of twice that or more counts 0."""
    words = [len(t.content.split()) for t in episode.turns if t.speaker == "tutor"]
    if not words:
        return 0.0
    return statistics.fmean(1.0 - min(1.0, max(0.0, w / max_words - 1)) for w in words)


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
    if cfg.brevity_weight > 0:
        raw["brevity"] = brevity(episode, cfg.max_words)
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
    # Ours, off by default (see the module docstring).
    compare: bool = False
    answer_check: bool = False
    leak_check: bool = False
    accuracy_gate: float = 0.0  # rubric accuracy <= this zeroes every objective (0 = off)
    brevity_weight: float = 0.0
    max_words: int = 60
    min_std: float = 0.0

    def weight(self, name: str) -> float:
        if name == "solve":
            return self.solve_weight
        if name == "brevity":
            return self.brevity_weight
        return float(self.weights.get(name, 1.0))


def score_rubric_episodes(
    episodes: Sequence[Episode],
    judge: ChatModel,
    cfg: MultiObjectiveConfig,
    reward_cfg: RewardConfig,
    group: int = 1,
) -> list[RubricScore]:
    """Rubric scores per episode; `reward` is the weighted mean objective (for logging only:
    training uses `multi_objective_advantages`). With `cfg.compare`, each `group` consecutive
    episodes share a problem and are rated side by side."""
    if cfg.compare and group > 1:
        rated = judge_rubric_groups(episodes, judge, group, cfg.judge_samples)
    else:
        rated = judge_rubric(episodes, judge, cfg.judge_samples)
    checked = judge_accuracy(episodes, judge, cfg.judge_samples) if cfg.answer_check else None
    out = []
    for i, (ep, (rubric, raws)) in enumerate(zip(episodes, rated, strict=True)):
        outputs = {"rubric": raws}
        if checked:
            accuracy, outputs["accuracy"] = checked[i]
            if accuracy is not None:  # unreadable: keep the rubric's own accuracy score
                rubric = rubric | {"accuracy": accuracy}
        if cfg.leak_check and says_answer_first(ep):
            rubric = rubric | {"leak": 1.0}
        r_sol = solve_rate(ep.final_attempts, ep.problem.answer)
        obj = objectives(ep, rubric, r_sol, cfg)
        rejected = {"leakage": cfg.leak_gate > 0 and rubric["leak"] <= cfg.leak_gate}
        if cfg.accuracy_gate > 0:
            rejected["accuracy"] = rubric["accuracy"] <= cfg.accuracy_gate
        gated = any(rejected.values())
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
                rejected_by=rejected,
                judge_outputs=outputs,
                rubric=rubric,
                objectives=obj,
                talk_ratio=talk_ratio(ep),
            )
        )
    return out


def multi_objective_advantages(
    scores: Sequence[RubricScore], group: int, cfg: MultiObjectiveConfig
) -> list[float]:
    """GRPO advantages from several objectives (see module docstring). A gated dialogue's is
    capped at 0: in a group where every dialogue is gated, the template term could favour one."""
    adv: list[float] = []
    for g in range(0, len(scores), group):
        chunk = scores[g : g + group]
        templ = [s.template for s in chunk]
        if cfg.aggregation == "linear":
            adv += group_advantages([s.reward for s in chunk], min_std=cfg.min_std)
            continue
        names = list(chunk[0].objectives)
        total_w = sum(cfg.weight(k) for k in names) or 1.0
        per = {
            k: group_advantages([s.objectives[k] for s in chunk], min_std=cfg.min_std)
            for k in names
        }
        if any(
            t != templ[0] for t in templ
        ):  # end bonus / truncation penalty as one more objective
            per["template"] = group_advantages(templ, min_std=cfg.min_std)
            total_w += 1.0
        adv += [
            sum((cfg.weight(k) if k != "template" else 1.0) * per[k][i] for k in per) / total_w
            for i in range(len(chunk))
        ]
    return [a if s.accepted else min(a, 0.0) for a, s in zip(adv, scores, strict=True)]


def rubric_summary(scores: Sequence[RubricScore]) -> dict[str, float]:
    out = {f"rubric_{d}": statistics.fmean(s.rubric[d] for s in scores) for d in scores[0].rubric}
    out["talk_ratio"] = statistics.fmean(s.talk_ratio for s in scores)
    out["leak_rate"] = statistics.fmean(s.leaked for s in scores)  # rubric leak gate hit
    # Near 1 means the judge is giving everything top marks and teaching the tutor nothing.
    out["perfect_rubric_rate"] = statistics.fmean(min(s.rubric.values()) == 5 for s in scores)
    if "brevity" in scores[0].objectives:
        out["brevity"] = statistics.fmean(s.objectives["brevity"] for s in scores)
    return out
