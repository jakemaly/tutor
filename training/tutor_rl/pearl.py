"""PEARL notebook: multi-objective multi-objective GRPO in the app's harness.

Same multi-turn GRPO loop as PedagogicalRL (grpo.py), with three changes from PEARL
(arXiv 2605.29582) and HeuristicEdu (arXiv 2607.22996):

1. **Reward = a rubric, not one pass/fail judge.** The judge scores leak, guide, load,
   accuracy, adaptive, robust and emotion (rubric.py); the student's post-dialog solve rate is
   one more objective. HeuristicEdu found a keyword "directness" penalty hurt under GRPO, so
   leaks are judged by an LLM rubric and gated, never counted by keyword overlap.
2. **Per-objective advantages.** Each objective is discretized, decayed by gamma ** turns, and
   normalized within its group before averaging (PEARL s. 2.4; their T4 -> T7 ablation).
3. **The harness and scripted students** (simulator.py): the app's system prompt, messy
   openers, "idk" loops, answer demands, injection.

It can start from the SFT notebook's adapter (PEARL and HeuristicEdu both cold-start with SFT
before RL); `[train] init_adapter` names it.
"""

from dataclasses import fields

from tutor_rl.grpo import GRPOTrainer
from tutor_rl.rubric import (
    MultiObjectiveConfig,
    multi_objective_advantages,
    rubric_summary,
    score_rubric_episodes,
)


def multi_objective_config(section: dict) -> MultiObjectiveConfig:
    allowed = {f.name for f in fields(MultiObjectiveConfig)}
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(
            f"[objectives] has unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    values = dict(section)
    if "dimensions" in values:
        values["dimensions"] = tuple(values["dimensions"])
    return MultiObjectiveConfig(**values)


class PearlTrainer(GRPOTrainer):
    """GRPOTrainer with the rubric reward and per-objective advantages."""

    def __init__(self, *args, objectives: MultiObjectiveConfig, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.objectives = objectives

    def score(self, episodes, group):
        scores = score_rubric_episodes(
            episodes, self.judge, self.objectives, self.cfg.reward, group
        )
        return scores, multi_objective_advantages(scores, group, self.objectives)

    def extra_metrics(self, scores) -> dict:
        return rubric_summary(scores)
