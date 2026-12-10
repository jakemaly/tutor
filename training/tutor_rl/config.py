"""Typed run configuration loaded from a TOML file in training/configs/."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EpisodeConfig:
    max_turns: int = 16  # total tutor + student messages (paper: 16)
    student_final_attempts: int = 8  # K post-dialog solutions for the solve rate (paper: K=8)
    # Who opens: "random" picks student- or tutor-initiated per problem, the same for every
    # rollout of that problem (paper, appendix A.2); "student" or "tutor" fixes it.
    initiator: str = "random"
    # "paper" (the paper's tutor prompt) or "harness" (the app's system prompt, harness.py).
    system_prompt: str = "paper"
    # Scripted students (simulator.py): persona name -> weight. Empty = the paper's student.
    personas: dict = field(default_factory=dict)
    # The tutor's end token is ignored (the dialogue goes on) until the student has replied to
    # the tutor this many times; each ignored attempt is counted on the episode. 0 = the paper.
    min_student_replies_to_end: int = 0


@dataclass(frozen=True)
class RewardConfig:
    """r = r_sol + (r_ped - 1) * lam + r_templ; with hard=True a rejected dialogue gets -lam."""

    lam: float = 0.75
    hard: bool = False
    judges: tuple[str, ...] = ("leakage", "helpfulness")  # prompts in prompts.JUDGES
    samples_per_judge: int = 2  # paper: "sample twice from each"
    template: bool = True  # appendix B: end-of-conversation bonus and truncation penalty
    end_bonus: float = 0.1
    length_penalty: float = 0.5
    # Ending is paid only once the student can solve it alone: the end bonus needs a post-dialog
    # solve rate of at least end_solve_threshold, and ending below it (or trying to end before
    # min_student_replies_to_end) costs unsolved_end_penalty. Defaults keep the paper's reward.
    end_needs_solve: bool = False
    end_solve_threshold: float = 0.5
    unsolved_end_penalty: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    """The whole file; sections without a dataclass yet are kept as plain dicts."""

    path: Path
    run_name: str
    seed: int
    episode: EpisodeConfig
    reward: RewardConfig
    tutor: dict
    student: dict
    judge: dict
    train: dict
    data: dict
    eval: dict
    text: str  # the TOML as written, saved next to every checkpoint
    gpu: dict = field(default_factory=dict)  # [gpu] max_fraction etc., see gpu_budget.py
    # Every section, including notebook-specific ones ([teacher], [sft], [objectives], ...).
    raw: dict = field(default_factory=dict)

    @property
    def output_dir(self) -> Path:
        return Path(self.train["output_dir"])


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    reward = dict(raw.get("reward", {}))
    if "judges" in reward:
        reward["judges"] = tuple(reward["judges"])
    return RunConfig(
        path=path,
        run_name=raw["run_name"],
        seed=raw.get("seed", 0),
        episode=EpisodeConfig(**raw.get("episode", {})),
        reward=RewardConfig(**reward),
        tutor=raw["tutor"],
        student=raw["student"],
        judge=raw["judge"],
        train=raw["train"],
        data=raw["data"],
        eval=raw.get("eval", {}),
        gpu=raw.get("gpu", {}),
        text=text,
        raw=raw,
    )
