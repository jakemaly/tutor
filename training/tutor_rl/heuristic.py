"""HeuristicEdu notebook: GRPO (arXiv 2607.22996) in the app's harness.

The same multi-turn GRPO loop as the PEARL notebook and week 1 (grpo.py), with HeuristicEdu's
reward (heuristic_reward.py: cognitive lift + engagement - directness, judged per tutor turn)
normalized within each group, as plain GRPO does. It starts from the SFT notebook's adapter,
as HeuristicEdu starts GRPO from its SFT model.
"""

from tutor_rl.grpo import GRPOTrainer
from tutor_rl.heuristic_reward import (
    HeuristicConfig,
    heuristic_summary,
    score_heuristic_episodes,
)
from tutor_rl.rewards import group_advantages


class HeuristicTrainer(GRPOTrainer):
    """GRPOTrainer with HeuristicEdu's reward, normalized within each group (plain GRPO)."""

    def __init__(self, *args, heuristic: HeuristicConfig, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.heuristic = heuristic

    def score(self, episodes, group):
        scores = score_heuristic_episodes(episodes, self.judge, self.heuristic, self.cfg.reward)
        advantages = []
        for g in range(0, len(scores), group):
            advantages += group_advantages([s.reward for s in scores[g : g + group]])
        return scores, advantages

    def extra_metrics(self, scores) -> dict:
        return heuristic_summary(scores)
