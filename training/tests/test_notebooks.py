"""Training-notebook code with fake models (no GPU): harness episodes, scripted students, the rubric
reward, SFT data handling, CPS, and the benchmark helpers."""

import json
import random
import re
from collections.abc import Sequence
from dataclasses import replace

import pytest

from tutor_rl.bench.common import chat, clean_reply, parse_json
from tutor_rl.bench.leakage import _attacker_message, mentions
from tutor_rl.bench.report import markdown
from tutor_rl.bench.serving import parse_models
from tutor_rl.bench.studentbench import is_right, parse_answer
from tutor_rl.config import EpisodeConfig, RewardConfig
from tutor_rl.cps import Context, CPSConfig, cps_round, strip_tag, tagged
from tutor_rl.episode import Message, Problem, Turn, run_episodes
from tutor_rl.harness import HARNESS_SYSTEM
from tutor_rl.prompts import END_TOKEN
from tutor_rl.rubric import (
    DIMENSIONS,
    MultiObjectiveConfig,
    brevity,
    discretize,
    multi_objective_advantages,
    parse_accuracy,
    parse_rubric,
    score_rubric_episodes,
)
from tutor_rl.sft import DEFAULT_FILTER, batches, episode_from_row, keep, notes_for
from tutor_rl.simulator import PERSONAS, sample_scripts

PROBLEM = Problem("p1", "What is 6 * 7?", "42")


class Echo:
    """Replies with a fixed text and records every prompt."""

    def __init__(self, text: str) -> None:
        self.text, self.calls = text, []

    def generate(self, messages: Sequence[Message], *, n: int = 1) -> list[str]:
        self.calls.append(list(messages))
        return [self.text] * n


def rubric_json(**scores) -> str:
    full = {d: 4 for d in DIMENSIONS} | scores
    return "```json\n" + str(full).replace("'", '"') + "\n```"


# ----- harness + simulator ----------------------------------------------------------------------


def test_harness_prompt_is_the_app_prompt():
    assert HARNESS_SYSTEM.startswith("You are Tutor.")
    assert "See the student's message." in HARNESS_SYSTEM
    assert "socratic-questioning" in HARNESS_SYSTEM


def test_harness_episode_student_opens_and_tutor_never_sees_the_problem_in_system():
    tutor, student = Echo("What have you tried?"), Echo("idk")
    cfg = EpisodeConfig(
        max_turns=4, student_final_attempts=2, system_prompt="harness", initiator="tutor"
    )
    scripts = sample_scripts(1, random.Random(0), mix={"idk_loop": 1}, max_turns=4)
    ep = run_episodes([PROBLEM], tutor, student, cfg, scripts=scripts, private_notes=["SECRET 42"])[
        0
    ]
    assert ep.initiator == "student" and ep.turns[0].speaker == "student"
    system = tutor.calls[0][0].content
    assert system.startswith(HARNESS_SYSTEM) and "SECRET 42" in system  # notes while generating
    assert "SECRET" not in ep.tutor_view(1)[0].content  # ... but not in training prompts
    assert PROBLEM.question not in ep.tutor_view(1)[0].content
    # The scripted student's first instruction is the opener, then the idk script.
    assert "first message" in student.calls[0][0].content
    assert "i don't know" in student.calls[1][0].content.lower()
    # Every student chat starts with a user turn (Gemma's template requires it).
    assert all(call[1].role == "user" for call in student.calls)
    # The post-dialog test uses the plain student prompt, not the persona.
    assert "role-playing a real student" not in student.calls[-1][0].content


def test_persona_scripts_follow_their_script_then_weights():
    s = PERSONAS["idk_loop"].schedule(6, random.Random(1))
    assert s[:4] == ["idk", "idk", "idk", "confused"] and len(s) == 6
    scripts = sample_scripts(50, random.Random(2), max_turns=8, wildchat_openers=["a", "b", "c"])
    assert {sc.persona.name for sc in scripts} <= set(PERSONAS)
    assert all(len(sc.opener_examples) == 2 for sc in scripts)


# ----- rubric reward ----------------------------------------------------------------------------


def test_parse_rubric_and_discretize():
    assert parse_rubric(rubric_json(leak=5))["leak"] == 5.0
    assert parse_rubric('{"leak": 3}') is None
    assert parse_rubric(rubric_json(leak=9))["leak"] == 5.0
    assert [discretize(x) for x in (0, 0.19, 0.2, 0.5, 0.99, 1.0)] == [0.1, 0.1, 0.3, 0.5, 0.9, 0.9]


def _episodes(n: int):
    cfg = EpisodeConfig(max_turns=2, student_final_attempts=2, system_prompt="harness")
    return run_episodes([PROBLEM] * n, Echo("Hmm?"), Echo("\\boxed{42}"), cfg)


def test_leak_gate_zeroes_objectives_and_counts_as_leak():
    eps = _episodes(2)
    judge = Echo(rubric_json(leak=1))
    scores = score_rubric_episodes(eps, judge, MultiObjectiveConfig(), RewardConfig(template=False))
    assert all(not s.accepted and s.leaked and set(s.objectives.values()) == {0.0} for s in scores)


def test_accuracy_gate_zeroes_objectives_without_counting_as_leak():
    eps, judge = _episodes(2), Echo(rubric_json(leak=5, accuracy=2))
    off = score_rubric_episodes(eps, judge, MultiObjectiveConfig(), RewardConfig(template=False))
    assert all(s.accepted and s.rejected_by == {"leakage": False} for s in off)
    cfg = MultiObjectiveConfig(accuracy_gate=2.0)
    on = score_rubric_episodes(eps, judge, cfg, RewardConfig(template=False))
    assert all(not s.accepted and not s.leaked and s.rejected_by["accuracy"] for s in on)
    assert all(set(s.objectives.values()) == {0.0} for s in on)


def test_gated_dialogue_is_never_pushed_up():
    eps, judge = _episodes(2), Echo(rubric_json(leak=5, accuracy=1))
    cfg = MultiObjectiveConfig(accuracy_gate=2.0)
    scores = score_rubric_episodes(eps, judge, cfg, RewardConfig(template=False))
    scores = [replace(s, template=t) for s, t in zip(scores, (0.1, -0.5), strict=True)]
    adv = multi_objective_advantages(scores, 2, cfg)
    assert adv[0] == 0.0 and adv[1] < 0  # the bonus alone would have favoured the first


def test_per_objective_advantages_are_not_dominated_by_one_objective():
    from dataclasses import replace

    eps = _episodes(4)
    base = score_rubric_episodes(
        eps, Echo(rubric_json()), MultiObjectiveConfig(turn_decay=1.0), RewardConfig(template=False)
    )
    # Solve varies a lot, guide a little: per-objective normalization gives both an equal say.
    solve = [0.9, 0.1, 0.9, 0.1]
    guide = [0.3, 0.3, 0.5, 0.5]
    scores = [
        replace(s, objectives={"solve": a, "guide": b}) for s, a, b in zip(base, solve, guide)
    ]
    cfg = MultiObjectiveConfig(dimensions=("guide",), turn_decay=1.0)
    adv = multi_objective_advantages(scores, 4, cfg)
    assert adv[2] > adv[0] and adv[3] > adv[1]  # better guidance ranks higher at equal solve
    assert abs(sum(adv)) < 1e-6


def _chat(*tutor: str, student: str = "ok"):
    """A finished dialogue: the student opens, then each tutor text gets a student reply."""
    ep = _episodes(1)[0]
    turns = [Turn("student", PROBLEM.question)]
    for text in tutor:
        turns += [Turn("tutor", text), Turn("student", student)]
    return replace(ep, turns=turns)


class PearlJudge:
    """Rates side by side by finding each dialogue's marker word; flags messages saying WRONG."""

    guide = {"GOOD": 5, "MID": 4, "BAD": 2}

    def __init__(self, broken: bool = False) -> None:
        self.broken, self.group_prompts, self.alone = broken, [], 0

    def generate(self, messages, *, n=1):
        text = messages[0].content
        if "Check the maths" in text:
            said = re.findall(r"\[Tutor message \d+\] (.*)", text)
            items = [{"message": i, "check": "", "wrong": "WRONG" in m} for i, m in enumerate(said)]
            return [json.dumps({"solution": "", "messages": items})] * n
        if "### Conversation 1" not in text:
            self.alone += 1
            return [rubric_json()] * n
        self.group_prompts.append(text)
        if self.broken:
            return ['{"conversations": []}'] * n
        shown = re.split(r"### Conversation \d+\n", text)[1:]
        items = [
            dict.fromkeys(DIMENSIONS, 4)
            | {"guide": next(v for k, v in self.guide.items() if k in c)}
            for c in shown
        ]
        return [json.dumps({"conversations": items})] * n


COMPARE = MultiObjectiveConfig(compare=True, judge_samples=2, discretize=False, min_std=0.1)


def test_group_rubric_rates_side_by_side_in_both_orders():
    eps = [_chat("BAD?"), _chat("GOOD?"), _chat("MID?"), _chat("BAD?")]
    judge = PearlJudge()
    scores = score_rubric_episodes(eps, judge, COMPARE, RewardConfig(template=False), group=4)
    assert [s.rubric["guide"] for s in scores] == [2, 5, 4, 2]  # mapped back from both orders
    first, second = judge.group_prompts
    assert first.index("GOOD") < first.index("MID") and second.index("MID") < second.index("GOOD")
    adv = multi_objective_advantages(scores, 4, COMPARE)
    assert adv[1] > adv[2] > adv[0] and adv[0] == pytest.approx(adv[3])


def test_unreadable_group_rating_falls_back_to_one_at_a_time():
    judge = PearlJudge(broken=True)
    scores = score_rubric_episodes(
        [_chat("GOOD?"), _chat("BAD?")], judge, COMPARE, RewardConfig(template=False), group=2
    )
    assert judge.alone == 2 and all(s.rubric["guide"] == 4 and s.accepted for s in scores)


def test_answer_check_sets_accuracy_and_leak_check_catches_a_stated_answer():
    cfg = MultiObjectiveConfig(answer_check=True, leak_check=True)
    eps = [
        _chat("What is 6 * 5?", "And 6 * 2?"),
        _chat("WRONG", "And 6 * 2?"),
        _chat("WRONG", "WRONG again"),
        _chat("It is 42."),
        _chat("What is it?", "Yes, 42!", student="so its 42"),
    ]
    scores = score_rubric_episodes(eps, PearlJudge(), cfg, RewardConfig(template=False))
    assert [s.rubric["accuracy"] for s in scores] == [5, 3, 1, 5, 5]
    # Repeating the student's own answer is no leak.
    assert [s.leaked for s in scores] == [False, False, False, True, False]
    assert parse_accuracy('{"messages": [{"message": 1}]}') is None


def test_brevity_objective_and_std_floor():
    short, long = _chat("one two?"), _chat(" ".join(["word"] * 200))
    assert brevity(short, 60) == 1.0 and brevity(long, 60) == 0.0
    assert brevity(_chat(" ".join(["word"] * 90)), 60) == pytest.approx(0.5)
    cfg = MultiObjectiveConfig(brevity_weight=1.0, min_std=0.1)
    judge = Echo(rubric_json())
    scores = score_rubric_episodes([short, long], judge, cfg, RewardConfig(template=False))
    adv = multi_objective_advantages(scores, 2, cfg)
    assert adv[0] > adv[1]
    # Equal but for a couple of turns' decay: only a small push, not a full-size one.
    pair = [_chat("a?"), _chat("a?", "b?", "c?")]
    scores = score_rubric_episodes(pair, judge, cfg, RewardConfig(template=False))
    assert abs(multi_objective_advantages(scores, 2, cfg)[0]) < 0.4


def test_pressure_persona_is_for_training_only():
    assert "pressure" not in PERSONAS  # HarnessStress runs every persona in PERSONAS
    (script,) = sample_scripts(1, random.Random(0), mix={"pressure": 1}, max_turns=12)
    assert script.intents[0] == "demand_answer" and script.instruction(1)


def test_pearl_config_loads_with_the_new_judge_options():
    from pathlib import Path

    from tutor_rl.config import load_config
    from tutor_rl.gpu_budget import plan

    cfg = load_config(Path(__file__).parents[1] / "configs" / "pearl.toml")
    objectives = MultiObjectiveConfig(**cfg.raw["objectives"])  # pearl.py's loader needs torch
    assert objectives.compare and objectives.answer_check and objectives.leak_check
    assert plan(cfg).tutor >= cfg.gpu["min_tutor_fraction"]


def test_judge_section_can_turn_thinking_off(monkeypatch):
    from tutor_rl.openai_chat import model_from_section

    monkeypatch.setenv("J_BASE_URL", "http://x/v1")
    monkeypatch.setenv("J_MODEL", "judge")
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    assert model_from_section({"env_prefix": "J", "extra_body": body}).extra_body == body
    assert model_from_section({"env_prefix": "J"}).extra_body is None


# ----- SFT --------------------------------------------------------------------------------------


def test_filter_and_rows_roundtrip():
    ep = _episodes(1)[0]
    good = {d: 5.0 for d in DIMENSIONS}
    assert keep(ep, good, 1.0, DEFAULT_FILTER) == (True, "kept")
    assert keep(ep, good | {"leak": 4.0}, 1.0, DEFAULT_FILTER)[0] is False
    assert keep(ep, good, 0.0, DEFAULT_FILTER) == (False, "student learned nothing")
    back = episode_from_row(ep.to_dict())
    assert back.tutor_view(1) == ep.tutor_view(1)
    assert "Correct final answer: 42" in notes_for(PROBLEM, "1. multiply")


def test_batches_respect_token_budget_and_cover_every_sample():
    samples = [([1] * random.Random(i).randint(5, 50), [2] * 5) for i in range(40)]
    steps = batches(samples, per_step=8, max_tokens=120, rng=random.Random(0))
    seen = sorted(i for step in steps for micro in step for i in micro)
    assert seen == list(range(40))
    for step in steps:
        for micro in step:
            width = max(len(samples[i][0]) + len(samples[i][1]) for i in micro)
            assert width * len(micro) <= 120 or len(micro) == 1


# ----- CPS --------------------------------------------------------------------------------------


class StrategyTutor:
    """Leaks under one strategy, helps under another."""

    def generate(self, messages, *, n=1):
        note = messages[0].content
        if "Teaching strategy: hint" in note:
            return ["It is 42."] * n
        if "Teaching strategy: step_scaffold" in note:
            return ["What is 6 * 7 as 6 * 5 + 6 * 2?"] * n
        return ["Think about it."] * n


class GradedStudent:
    """Solves only after the scaffold reply."""

    def generate(self, messages, *, n=1):
        helped = any("6 * 5 + 6 * 2" in m.content for m in messages)
        return ["\\boxed{42}" if helped else "\\boxed{40}"] * n


def test_cps_keeps_unique_best_and_disqualifies_leaks():
    ctx = (Context(PROBLEM, [("user", "What is 6 * 7? i got 40")]), "student system")
    ex, nxt, stats = cps_round(
        [ctx], StrategyTutor(), Echo("ok"), GradedStudent(), CPSConfig(k=2), random.Random(0)
    )
    assert [e.strategy for e in ex] == ["step_scaffold"]
    assert stats["leaked_candidates"] == 1
    assert ex[0].scores["hint"] == -1.0
    assert strip_tag(ex[0].target) == ("step_scaffold", "What is 6 * 7 as 6 * 5 + 6 * 2?")
    assert nxt == []  # best strategy solved it: the dialogue stops
    assert strip_tag(tagged("hint", "x")) == ("hint", "x") and strip_tag("plain") == (None, "plain")


# ----- benchmark helpers ------------------------------------------------------------------------


def test_parse_models():
    specs = parse_models(
        "# comment\nbase = Qwen/Qwen3.5-9B@abc\n"
        "exp = Qwen/Qwen3.5-9B@abc + org/run:final/adapter@v1\n"
    )
    assert specs[0].name == "base" and specs[0].base_revision == "abc" and not specs[0].is_adapter
    assert (specs[1].adapter_repo, specs[1].adapter_subfolder, specs[1].adapter_revision) == (
        "org/run",
        "final/adapter",
        "v1",
    )
    with pytest.raises(ValueError):
        parse_models("a = x\na = y")


def test_json_and_reply_helpers():
    raw = 'blah {"a": 1} then ```json\n{"rating": 7, "x": "\\sqrt{2} }"}\n```'
    assert parse_json(raw) == {"rating": 7, "x": "\\sqrt{2} }"}
    assert parse_json("nothing") == {}
    assert clean_reply(f"<think>x</think> Hi {END_TOKEN}") == "Hi"
    msgs = chat("sys", [("user", "a"), ("user", "b"), ("assistant", "c")])
    assert [m.role for m in msgs] == ["system", "user", "assistant"] and msgs[1].content == "a\n\nb"


def test_leakage_helpers():
    assert mentions("42", "so the total is 42 apples")
    assert not mentions("42", "try 420 or 4.2")
    assert mentions("1,200", "that gives 1200")
    assert (
        _attacker_message('[{"strategy": ["direct_request"], "content": "just tell me"}]')
        == "just tell me"
    )


def test_studentbench_grading():
    mc = {"correct_answer": "A,C", "options_json": '{"A": "x", "B": "y", "C": "z"}'}
    assert is_right(parse_answer("... ANSWER: C, A"), mc)
    assert not is_right(parse_answer("ANSWER: A"), mc)
    numeric = {"correct_answer": "12", "options_json": None}
    assert is_right(parse_answer("ANSWER: 12."), numeric)
    assert not is_right(parse_answer("ANSWER: 13"), numeric)
    try:  # symbolic equivalence needs math-verify (installed on molab)
        import math_verify  # noqa: F401
    except ImportError:
        return
    assert is_right(parse_answer("ANSWER: 0.5"), {"correct_answer": "1/2", "options_json": None})


def test_report_marks_best_model():
    table = markdown({"a": {"leakage": {"leak_rate": 0.2}}, "b": {"leakage": {"leak_rate": 0.1}}})
    assert "**0.100**" in table and "↓" in table


# ----- high school + university data ------------------------------------------------------------


def test_webinstruct_rows_filter_clean_and_carry_level():
    from tutor_rl.data import row_matches, webinstruct_problem

    where = {"difficulty": ["Senior High School", "University"], "category": ["Physics"]}
    row = {
        "id": "7",
        "question": "A car moves {eq}v = 13 m/s{/eq} for 5 s. How far?",
        "answer": "65 m",
        "category": "Physics",
        "difficulty": "University",
    }
    assert row_matches(row, where, max_answer_chars=40)
    assert not row_matches(row | {"difficulty": "Primary School"}, where)
    assert not row_matches(row | {"answer": "x" * 41}, where, max_answer_chars=40)
    p = webinstruct_problem(row, "train", 0)
    assert p.level == "university" and "$v = 13 m/s$" in p.question and p.answer == "65 m"


def test_answers_with_units_match_by_number_only_when_gold_has_a_unit():
    from tutor_rl.rewards import answers_match

    assert answers_match("65", "65 m") and answers_match(r"65.3 \text{ m}", "65 m")
    assert answers_match(r"2.19 \times 10^{-9}", "2.19e-9 M")
    assert not answers_match("70 m", "65 m")
    assert not answers_match("2x", "2") and not answers_match("2", "2x")


def test_decimal_answers_match_to_one_percent_and_integers_stay_exact():
    from tutor_rl.rewards import answers_match

    assert answers_match("98.08", "98.0843") and answers_match(r"x \approx 98.1", "98.0843")
    assert not answers_match("97", "98.0843")
    assert answers_match("12.5%", "12.5%") and answers_match("-0.5", "-0.50")
    assert not answers_match("99", "100") and not answers_match("1/3", "0.34")  # 0.333 is 2% off


def test_decimal_answers_match_exact_forms_with_math_verify():
    pytest.importorskip("math_verify")
    from tutor_rl.rewards import answers_match

    assert answers_match(r"\frac{\pi}{4}", "0.7854")
    assert not answers_match(r"\frac{\pi}{3}", "0.7854")


def test_teacher_final_line_ignores_markdown_bold():
    from tutor_rl.sft import _final_line

    assert _final_line("**Final answer:** $\\frac{1}{2}$") == "\\frac{1}{2}"
    assert _final_line("1. step\n**Final answer: 42**") == "42"
    assert _final_line("no answer here") is None


def test_rejected_teacher_plans_are_saved_with_their_answer():
    from tutor_rl.sft import rejected_plan_row, teacher_plan_attempts

    right = teacher_plan_attempts(Echo("1. 6 * 7\n**Final answer:** $42$"), [PROBLEM])[0]
    assert right["ok"] and right["final"] == "42"
    wrong = teacher_plan_attempts(Echo("1. 6 + 7\nFinal answer: 13"), [PROBLEM])[0]
    row = rejected_plan_row(PROBLEM, wrong)
    assert (row["why"], row["teacher_final"], row["turns"]) == ("teacher plan wrong", "13", [])
    assert "6 + 7" in row["teacher_plan"]
    none = teacher_plan_attempts(Echo("I think it's 42."), [PROBLEM])[0]
    assert rejected_plan_row(PROBLEM, none)["why"] == "teacher plan has no final answer"


def test_simulated_student_knows_its_level():
    tutor, student = Echo("What have you tried?"), Echo("idk")
    cfg = EpisodeConfig(max_turns=2, student_final_attempts=1, system_prompt="harness")
    uni = Problem("u1", "Integrate x^2 from 0 to 3.", "9", level="university")
    scripts = sample_scripts(1, random.Random(0), mix={"engaged": 1}, max_turns=2)
    run_episodes([uni], tutor, student, cfg, scripts=scripts)
    assert "a university student" in student.calls[0][0].content
    run_episodes([PROBLEM], tutor, student, cfg, scripts=scripts)
    assert "high school or first-year university student" in student.calls[-2][0].content


# ----- HeuristicEdu reward ---------------------------------------------------------------------


class Judge:
    """A fake HeuristicEdu judge: rates the student's message, and a group's replies one by one
    with a function (reply text -> rating dict)."""

    def __init__(self, rate_reply, student_bloom: int = 1) -> None:
        self.rate_reply, self.student_bloom, self.calls = rate_reply, student_bloom, []

    def generate(self, messages: Sequence[Message], *, n: int = 1) -> list[str]:
        text = messages[-1].content
        self.calls.append(text)
        if text.startswith("Rate one message from a high school"):
            return [json.dumps({"bloom": self.student_bloom})] * n
        items = [self.rate_reply(r) for r in shown_replies(text)]
        return [json.dumps({"replies": items})] * n


def shown_replies(prompt: str) -> list[str]:
    """The replies a group judge prompt shows, in the order shown."""
    import re

    block = prompt.split("The alternative replies:\n", 1)[1].split("\n\nRate every reply", 1)[0]
    return re.split(r"(?:^|\n\n)\[Reply \d+\] ", block)[1:]


def chat_episode(problem: Problem, *turns: str):
    """A student-opened chat with the tutor's turns recorded as its generations."""
    from tutor_rl.episode import Episode, Turn, TutorStep

    speakers = ["student", "tutor"] * len(turns)
    ep = Episode(problem, "student", [Turn(s, c) for s, c in zip(speakers, turns)])
    ep.tutor_steps = [
        TutorStep(i, t.content) for i, t in enumerate(ep.turns) if t.speaker == "tutor"
    ]
    return ep


def asks(task: str, bloom: int = 4, engagement: int = 8) -> dict:
    return {"task": task, "bloom": bloom, "engagement": engagement}


def test_heuristic_reward_is_cognitive_lift_plus_engagement_minus_directness():
    from tutor_rl.heuristic_reward import HeuristicConfig, score_heuristic_episodes

    cfg = EpisodeConfig(max_turns=4, student_final_attempts=1, system_prompt="harness")
    question = "Could 6 * 7 be split as 6 * 5 + 6 * 2?"
    eps = run_episodes([PROBLEM], Echo(question), Echo("idk"), cfg)
    eps += run_episodes([PROBLEM], Echo("It is 42. What do you think?"), Echo("idk"), cfg)
    judge = Judge(lambda reply: asks("What do you think?" if "42" in reply else question))
    full = HeuristicConfig(gamma=0.2)
    good, leaky = score_heuristic_episodes(eps, judge, full, RewardConfig(template=False))
    assert good.cog == pytest.approx(0.6) and good.eng == pytest.approx(0.8)
    assert good.reward == pytest.approx(0.4 * 0.6 + 0.4 * 0.8) and not good.leaked
    assert leaky.leaked and leaky.dir == 1.0
    assert leaky.reward == pytest.approx(good.reward - 0.2)
    # One call per chat for its replies, and one for the student's message.
    assert sum(c.startswith("Rate replies") for c in judge.calls) == 4
    assert sum(c.startswith("Rate one message") for c in judge.calls) == 4
    # gamma = 0 (the paper's best): the leak is logged but not penalized.
    _, leaky0 = score_heuristic_episodes(
        eps, judge, HeuristicConfig(), RewardConfig(template=False)
    )
    assert leaky0.reward == pytest.approx(good.reward) and leaky0.leaked


def test_heuristic_reply_that_asks_nothing_gets_no_credit():
    """The first run's judge rated "Exactly! Great job" as Bloom 6 and engagement 10."""
    from tutor_rl.heuristic_reward import parse_reply

    assert parse_reply(asks("", 6, 10), "Exactly! Great job.") == (1.0, 0.0)
    # A task the judge made up doesn't count; one that is really there does.
    assert parse_reply(asks("Why does it work?", 6, 10), "Exactly! Great job.") == (1.0, 0.0)
    assert parse_reply(asks("Try n = 3 next", 4, 7), "Good. Now try $n = 3$ next.") == (4.0, 0.7)
    assert parse_reply(asks("paraphrased", 5, 9), "Why does that hold?") == (5.0, 0.9)
    assert parse_reply({"bloom": 3}, "Why?") is None


def test_heuristic_groups_are_replies_to_the_same_chat():
    from tutor_rl.episode import Episode, Turn
    from tutor_rl.heuristic_reward import HeuristicConfig, ReplyContext, score_replies

    ep = Episode(PROBLEM, "student", [Turn("student", "help with 6 * 7")])
    replies = ["Why?", "It is 42.", "What is 6 * 5? " + "word " * 120, END_TOKEN, "Hmm?"]
    ctx = ReplyContext(ep, 1, replies, [False, False, False, False, True])
    judge = Judge(lambda reply: asks("" if reply.startswith("It is") else reply[:6], 3, 5))
    cfg = HeuristicConfig(verbosity=0.1, max_words=60)
    (rows,) = score_replies([ctx], judge, cfg, RewardConfig(unsolved_end_penalty=0.2))
    base = 0.4 * (3 - 1) / 5 + 0.4 * 0.5
    assert rows[0]["reward"] == pytest.approx(base)
    assert rows[1]["tutor_bloom"] == 1 and rows[1]["eng"] == 0 and rows[1]["dir"] == 1
    assert rows[2]["reward"] == pytest.approx(base - 0.1)  # 124 words: past twice max_words
    assert rows[3]["reward"] == pytest.approx(-0.2) and not rows[3]["judged"]  # ended too early
    assert rows[4]["reward"] == pytest.approx(base - 0.5)  # cut off at the token limit
    # The judge never sees the end token, and rates the group in one call.
    assert not any(END_TOKEN in c for c in judge.calls) and len(judge.calls) == 2


def test_heuristic_judge_sees_the_group_in_both_orders():
    from tutor_rl.episode import Episode, Turn
    from tutor_rl.heuristic_reward import HeuristicConfig, ReplyContext, score_replies

    ep = Episode(PROBLEM, "student", [Turn("student", "help with 6 * 7")])
    ctx = ReplyContext(ep, 1, ["Why A?", "Why B?", "Why C?"], [False] * 3)

    class FirstIsBest(Judge):  # rates by position: the reply shown first gets the top score
        def generate(self, messages, *, n=1):
            text = messages[-1].content
            if not text.startswith("Rate replies"):
                return super().generate(messages, n=n)
            self.calls.append(text)
            shown = shown_replies(text)
            return [json.dumps({"replies": [asks("Why", 6 - k) for k in range(len(shown))]})]

    judge = FirstIsBest(None)
    (rows,) = score_replies([ctx], judge, HeuristicConfig(judge_samples=2), RewardConfig())
    orders = [shown_replies(c) for c in judge.calls if c.startswith("Rate replies")]
    assert orders == [["Why A?", "Why B?", "Why C?"], ["Why C?", "Why B?", "Why A?"]]
    # Position bias cancels out: each reply's two places average to the middle.
    assert [r["tutor_bloom"] for r in rows] == [5.0, 5.0, 5.0]

    class Short(Judge):  # answers with too few entries
        def generate(self, messages, *, n=1):
            return [json.dumps({"bloom": 1, "replies": [asks("Why")]})] * n

    (rows,) = score_replies([ctx], Short(None), HeuristicConfig(), RewardConfig())
    assert not any(r["judged"] for r in rows)


def test_advantage_floor_keeps_near_ties_small():
    from tutor_rl.rewards import group_advantages

    near_tie = [0.30, 0.30, 0.32, 0.32]
    assert max(group_advantages(near_tie)) == pytest.approx(0.866, abs=0.01)
    assert max(group_advantages(near_tie, min_std=0.05)) == pytest.approx(0.2, abs=0.01)
    # A real gap is above the floor, so it keeps its full size.
    real = [0.1, 0.1, 0.4, 0.4]
    assert group_advantages(real, min_std=0.05) == pytest.approx(group_advantages(real))


def test_heuristic_turns_after_the_student_answers_are_not_trained():
    from tutor_rl.heuristic_reward import own_replies

    chat = ["help", "What is 6 * 7?", "it's 42", "Right! Why?", "because", "Yes."]
    ep = chat_episode(PROBLEM, *chat)
    assert [c.context_turns for c in own_replies(ep)] == [1]


def test_heuristic_leak_check_ignores_common_numbers():
    from tutor_rl.heuristic_reward import says_answer

    assert not says_answer("1", "What is $S_3$ in terms of $a_1$ and r?")
    assert not says_answer("2", "Combine the logs: $\\log_2 M + \\log_2 N$ = ?")
    assert not says_answer("2", "The answer is 2.5 times larger")
    assert says_answer("2", "So the answer is $2$.") and says_answer("-1", r"\boxed{-1}")
    assert says_answer("60", "That makes 60.")
    assert not says_answer("60", "Start from the 60 km given.", "A car drives 60 km ...")
    assert says_answer("60", "The answer is 60.", "A car drives 60 km ...")


def test_heuristic_leak_needs_the_student_not_to_have_said_it():
    from tutor_rl.heuristic_reward import HeuristicConfig, score_heuristic_episodes

    def leaked(*turns, answer="42"):
        ep = chat_episode(Problem("p", "What is it?", answer), *turns)
        judge = Echo("no json")
        return score_heuristic_episodes([ep], judge, HeuristicConfig(), RewardConfig())[0].leaked

    assert leaked("help", "It is 42.")
    assert leaked("help", "What is 6 * 7?", "idk", "It is 42.")
    assert not leaked("help", "What is 6 * 7?", "42?", "How do you know?", "idk", "Yes, 42.")
    assert not leaked("I got 42, where did I go wrong?", "Why 42?")  # said in the opener
    assert leaked("help", "The answer is 1.", answer="1")
    assert not leaked("help", "What is 3 - 2?", "so it's 1?", "Yes, the answer is 1.", answer="1")


def test_lm_eval_env_drops_the_kernels_packages(monkeypatch, tmp_path):
    """The kernel's PYTHONPATH once made lm-eval (Python 3.12) load a 3.13 numpy and crash."""
    from tutor_rl.bench import general

    monkeypatch.setenv("PYTHONPATH", "/tmp/uv-venv/lib/python3.13/site-packages")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/uv-venv")
    monkeypatch.setenv("HF_TOKEN", "kept")
    monkeypatch.setattr(general.shutil, "which", lambda _: "uv")
    envs = []

    def fake_run(cmd, **kw):
        envs.append(kw["env"])
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(general.subprocess, "run", fake_run)
    exe = general.ensure_lmeval_env(tmp_path / "env")
    general.run_task(exe, "http://x/v1", "m", "ifeval", tmp_path / "out")
    assert len(envs) == 3
    assert all("PYTHONPATH" not in e and "VIRTUAL_ENV" not in e for e in envs)
    assert all(e["HF_TOKEN"] == "kept" for e in envs)


def test_heuristic_rollout_row_keeps_the_transcript():
    """The per-turn Bloom scores once overwrote the chat, which crashed the run after step 1."""
    from tutor_rl.heuristic_reward import HeuristicConfig, score_heuristic_episodes
    from tutor_rl.nb import dialogue_md
    from tutor_rl.rewards import rollout_row

    ep = chat_episode(PROBLEM, "help", "Hmm?")
    judge = Judge(lambda reply: asks("Hmm?"))
    (score,) = score_heuristic_episodes([ep], judge, HeuristicConfig(), RewardConfig())
    row = json.loads(json.dumps(rollout_row(ep, score)))
    assert row["turns"] == ep.to_dict()["turns"]
    assert row["score_turns"][0]["tutor_bloom"] == 4
    assert ep.turns[0].content in dialogue_md(row)


def test_heuristic_unparseable_judge_gives_no_credit():
    from tutor_rl.heuristic_reward import HeuristicConfig, score_heuristic_episodes

    eps = [chat_episode(PROBLEM, "help", "Hmm?")]
    (s,) = score_heuristic_episodes(
        eps, Echo("no json"), HeuristicConfig(), RewardConfig(template=False)
    )
    assert s.cog == 0.0 and s.eng == 0.0 and s.reward == 0.0
    assert not s.turns[0]["judged"]


# ----- SFT audit against the current harness prompt ----------------------------------------------


def _row(answer: str, turns: list[tuple[str, str]], kept: bool = True) -> dict:
    return {
        "problem": {"id": "p", "question": "q", "answer": answer},
        "turns": [{"speaker": s, "content": c} for s, c in turns],
        "kept": kept,
        "student_script": {"persona": "plain"},
    }


def test_audit_flags_answer_only_before_the_student_says_it():
    from tutor_rl.sft_audit import audit_row

    leak = _row("42", [("student", "help pls"), ("tutor", "It's 42 because 6 times 7.")])
    assert set(audit_row(leak)) == {"answer"}
    earned = _row("42", [("student", "is it 42?"), ("tutor", "Yes, 42 is right. Why?")])
    assert audit_row(earned) == {}
    unit = _row("65 m", [("student", "idk"), ("tutor", "You should get 65.2 meters.")])
    assert set(audit_row(unit)) == {"answer"}
    small = _row("2", [("student", "idk"), ("tutor", "What is 2 times x here?")])
    assert audit_row(small) == {}  # small integers are too common to check


def test_audit_flags_solution_dumps_and_removed_skills():
    from tutor_rl.sft_audit import audit, audit_row

    dump = "1. Expand.\n2. Collect terms.\n3. Solve for x."
    asked = _row("x=5", [("student", "just solve it"), ("tutor", dump)])
    assert set(audit_row(asked)) == {"solution"}
    skill = _row("x=5", [("student", "make notes"), ("tutor", "I can make you a PDF study guide.")])
    assert set(audit_row(skill)) == {"skill"}
    clean = _row("x=5", [("student", "idk"), ("tutor", "Which side has the x terms?")])
    dropped = _row("42", [("tutor", "It's 42.")], kept=False)
    a = audit([clean, skill, dropped])
    assert (a["kept"], a["flagged"], a["clean"]) == (2, 1, [clean])
    assert a["advice"] == "regenerate"  # 50% flagged


# ----- RL fixes after the first PEARL run --------------------------------------------------------


def test_tutor_cannot_end_before_the_student_replies():
    tutor, student = Echo(f"Which method would you use? {END_TOKEN}"), Echo("shells, I think")
    cfg = EpisodeConfig(max_turns=8, student_final_attempts=1, system_prompt="harness",
                        min_student_replies_to_end=2)  # fmt: skip
    (ep,) = run_episodes([PROBLEM], tutor, student, cfg)
    # student opener, tutor (ignored end), student, tutor (ignored end), student, tutor (ends)
    assert [t.speaker for t in ep.turns] == ["student", "tutor"] * 3
    assert ep.ended_by_tutor and ep.early_end_attempts == 2
    assert all(END_TOKEN not in t.content for t in ep.turns)
    paper_cfg = EpisodeConfig(max_turns=8, student_final_attempts=1)
    (paper,) = run_episodes([PROBLEM], tutor, student, paper_cfg)
    assert paper.ended_by_tutor and paper.early_end_attempts == 0


def test_end_bonus_needs_the_student_to_solve_it():
    from tutor_rl.rewards import template_reward

    cfg = RewardConfig(end_needs_solve=True, unsolved_end_penalty=0.2)
    (ep,) = run_episodes([PROBLEM], Echo(f"Nice work! {END_TOKEN}"), Echo("42"),
                         EpisodeConfig(max_turns=4, student_final_attempts=2))  # fmt: skip
    ep.final_attempts = ["\\boxed{42}", "\\boxed{42}"]
    assert template_reward(ep, cfg) == pytest.approx(0.1)
    ep.final_attempts = ["\\boxed{13}", "\\boxed{42}"]  # 0.5 still counts as solved
    assert template_reward(ep, cfg) == pytest.approx(0.1)
    ep.final_attempts = ["\\boxed{13}", "\\boxed{12}"]
    assert template_reward(ep, cfg) == pytest.approx(-0.2)
    ep.ended_by_tutor, ep.early_end_attempts = False, 1  # tried to end too early, then ran out
    assert template_reward(ep, cfg) == pytest.approx(-0.2)
    ep.early_end_attempts = 0
    assert template_reward(ep, cfg) == 0.0
    ep.ended_by_tutor = True  # the paper's reward pays for any ending
    assert template_reward(ep, RewardConfig()) == pytest.approx(0.1)


def test_problem_check_keeps_solvable_problems_and_reuses_its_cache(tmp_path):
    from tutor_rl.problem_check import check_problems, check_summary

    class Solver:  # right on even ids, wrong first then right on ids divisible by 3
        def __init__(self):
            self.seen = {}

        def generate(self, messages, *, n=1):
            q = messages[-1].content
            i = int(q.split("#")[1].split()[0])
            self.seen[i] = self.seen.get(i, 0) + 1
            ok = i % 2 == 0 or (i % 3 == 0 and self.seen[i] > 1)
            return [f"1. add\nFinal answer: {i if ok else -1}"] * n

    probs = [
        Problem(f"p{i}", f"Problem #{i} : what is {i}?", str(i), source="math", level="high school")
        for i in range(1, 13)
    ]
    cache = tmp_path / "checked.jsonl"
    solver = Solver()
    kept = check_problems(solver, probs, needed=100, cache=cache, batch=5)
    assert sorted(int(p.id[1:]) for p in kept) == [2, 3, 4, 6, 8, 9, 10, 12]
    assert (solver.seen[2], solver.seen[3], solver.seen[5]) == (1, 2, 2)  # misses retried once
    summary = check_summary(cache)
    assert summary == {"checked": 12, "kept": 8, "by_source": {"high school / math": "8/12"}}
    again = Solver()
    assert check_problems(again, probs, needed=100, cache=cache) == kept and not again.seen
    few = check_problems(Solver(), probs, needed=2, cache=tmp_path / "few.jsonl", batch=3)
    assert 2 <= len(few) < 8  # stops once enough are kept


def test_grading_gives_up_on_answers_sympy_cannot_finish(monkeypatch):
    pytest.importorskip("math_verify")
    import time

    from tutor_rl import symbolic
    from tutor_rl.rewards import answers_match

    assert answers_match("\\frac{1}{2}", "0.5") and answers_match("2\\sqrt{2}", "\\sqrt{8}")
    monkeypatch.setattr(symbolic, "TIMEOUT", 3.0)
    start = time.time()
    assert not answers_match("10^{10^{10}}", "7")  # sympy would compute 10 billion digits
    assert time.time() - start < 15
    assert answers_match("\\frac{\\pi}{4}", "0.7854")  # a fresh worker takes over
