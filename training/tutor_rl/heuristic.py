"""HeuristicEdu notebook: GRPO (arXiv 2607.22996) in the app's harness.

As in the paper, a GRPO group is G tutor replies to the same chat. Each step:
  1. roll out one dialogue per problem with the current tutor and a scripted student;
  2. at every tutor turn where the student hasn't stated the answer yet, sample G - 1 more
     replies next to the one the dialogue used;
  3. score each reply on its own (heuristic_reward.py), normalize within the group, update.

It starts from the SFT notebook's adapter, and `[train] kl_reference = "init"` keeps the KL term
pulling towards that adapter instead of the untrained base model.
"""

import random
import statistics
import time

import torch

from tutor_rl.episode import generate_many, pick_initiators, run_episodes
from tutor_rl.grpo import GRPOTrainer, Sample
from tutor_rl.heuristic_reward import (
    HeuristicConfig,
    ReplyContext,
    episode_score,
    own_replies,
    reply_summary,
    score_replies,
)
from tutor_rl.rewards import group_advantages, summarize


class HeuristicTrainer(GRPOTrainer):
    """GRPOTrainer with HeuristicEdu's reward and one group per tutor turn."""

    def __init__(self, *args, heuristic: HeuristicConfig, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.heuristic = heuristic

    def sample_groups(self, episodes) -> list[ReplyContext]:
        """Every open tutor turn of the dialogues, with `episodes_per_problem` replies each."""
        extra = self.cfg.train["episodes_per_problem"] - 1
        contexts = [c for ep in episodes for c in own_replies(ep)]
        views = [c.episode.tutor_view(c.context_turns) for c in contexts]
        more = generate_many(self.policy, views, n=extra)
        return [
            ReplyContext(
                c.episode,
                c.context_turns,
                c.replies + list(texts),
                c.truncated + [self.policy.was_truncated(view, t) for t in texts],
            )
            for c, view, texts in zip(contexts, views, more, strict=True)
        ]

    def step(self) -> dict:
        start = time.time()
        problems = self.next_problems()
        rng = random.Random(self.cfg.seed * 1_000_003 + self.step_count)
        torch.manual_seed(self.cfg.seed + self.step_count)
        self.policy.records.clear()
        self.policy.use_adapter = True
        episodes = run_episodes(
            problems,
            self.policy,
            self.student,
            self.cfg.episode,
            initiators=pick_initiators(len(problems), self.cfg.episode, rng),
            final_student=self.final_student,
            scripts=self.student_scripts(len(problems), 1, rng),
        )
        contexts = self.sample_groups(episodes)
        dialog_time = time.time() - start
        groups = score_replies(contexts, self.judge, self.heuristic, self.cfg.reward)
        rollout_time = time.time() - start

        samples = []
        for ctx, rows in zip(contexts, groups, strict=True):
            prompt = self.policy.prompt_ids(ctx.episode.tutor_view(ctx.context_turns))
            rewards = [r["reward"] for r in rows]
            advantages = group_advantages(rewards, min_std=self.heuristic.min_std)
            for row, adv in zip(rows, advantages, strict=True):
                row["advantage"] = adv
                completion = self.policy.completion_ids(prompt, row["reply"])
                if completion and abs(adv) >= 1e-8:
                    samples.append(Sample(prompt, completion, adv))
        update = self._update(samples) if samples else {"skipped_update": True}
        self.step_count += 1

        # The dialogue's own reply is the first of each group.
        scores = [
            episode_score(
                ep, [g[0] for c, g in zip(contexts, groups, strict=True) if c.episode is ep]
            )
            for ep in episodes
        ]
        metrics = {
            "step": self.step_count,
            **summarize(episodes, scores),
            "talk_ratio": statistics.fmean(s.talk_ratio for s in scores),
            **reply_summary(groups),
            "groups": len(groups),
            "zero_signal_groups": statistics.fmean(
                len({r["reward"] for r in g}) == 1 for g in groups
            )
            if groups
            else 1.0,
            "samples": len(samples),
            "tutor_tokens": sum(len(s.completion_ids) for s in samples),
            "lr": self.scheduler.get_last_lr()[0],
            "dialog_seconds": round(dialog_time, 1),
            "judge_seconds": round(rollout_time - dialog_time, 1),
            "rollout_seconds": round(rollout_time, 1),
            "step_seconds": round(time.time() - start, 1),
            "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 1)
            if torch.cuda.is_available()
            else 0.0,
            **update,
        }
        extras = [
            {
                "groups": [
                    {"context_turns": c.context_turns, "replies": g}
                    for c, g in zip(contexts, groups, strict=True)
                    if c.episode is ep
                ]
            }
            for ep in episodes
        ]
        self._log(metrics, episodes, scores, extras)
        return metrics
