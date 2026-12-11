"""Tutoring episodes: tutor and simulated student alternate, then the student is tested.

PROVISIONAL INTERFACE. Issue #46 says to build on the "Sprint 1 episode/model interfaces";
none exist in the repo yet. Replace `ChatModel`, `Problem`, and `Episode` with those once they
are confirmed, keeping `run_episodes` and `rewards.score_episodes` as the PedagogicalRL logic.

`run_episodes` advances many dialogues in lockstep so each model call is batched: the tutor
policy generates one turn for every open dialogue at once, and the student endpoint receives
its requests concurrently. `run_episode` is the single-dialogue special case.

Paper setup (section 5.1, appendix A.2): each dialogue starts from an empty history and only the
problem. Either the student opens with an attempt, or the tutor opens and elicits one; the
choice is random per problem and shared by every rollout of that problem. At most 16 messages.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from tutor_rl.config import EpisodeConfig
from tutor_rl.harness import tutor_system
from tutor_rl.prompts import (
    END_TOKEN,
    STUDENT_FINAL,
    STUDENT_PRE_DIALOG,
    STUDENT_SYSTEM,
)
from tutor_rl.simulator import StudentScript

Role = Literal["system", "user", "assistant"]
STUDENT_CUE = "(You open the chat with the tutor.)"
Speaker = Literal["tutor", "student"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


class ChatModel(Protocol):
    """Anything that turns a chat history into one reply (vLLM, OpenAI-compatible API, fake).

    Models may also define `generate_batch(conversations, *, n=1) -> list[list[str]]` to answer
    several conversations in one call; `generate_many` falls back to looping `generate`.
    A tutor may define `was_truncated(messages, text) -> bool` (hit the token limit).
    """

    def generate(self, messages: Sequence[Message], *, n: int = 1) -> list[str]: ...


def generate_many(
    model: ChatModel, conversations: Sequence[Sequence[Message]], *, n: int = 1
) -> list[list[str]]:
    if not conversations:
        return []
    batch = getattr(model, "generate_batch", None)
    if batch is not None:
        return batch(conversations, n=n)
    return [model.generate(c, n=n) for c in conversations]


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    answer: str  # ground-truth final answer as written in the dataset (LaTeX allowed)
    source: str = ""  # Big-Math sub-source, e.g. "cn_k12"
    solve_rate: float | None = None  # dataset's Llama-3.1-8B solve rate (64 samples)
    level: str = ""  # "high school" or "university": who the simulated student is


@dataclass
class Turn:
    speaker: Speaker
    content: str


@dataclass
class TutorStep:
    """One tutor generation: what the tutor saw and exactly what it wrote.

    `context_turns` is how many of `Episode.turns` preceded the generation, so the trainer can
    rebuild the prompt with `Episode.tutor_view(context_turns)`. `output` is the raw text,
    including the end token, which is what the policy is optimized on. `truncated` means the
    turn hit the token limit without a stop token (appendix B's length penalty).
    """

    context_turns: int
    output: str
    truncated: bool = False


def _alternate(msgs: list[Message]) -> list[Message]:
    """Join back-to-back messages of the same role, as strict chat templates require."""
    out: list[Message] = []
    for m in msgs:
        if out and out[-1].role == m.role:
            out[-1] = Message(m.role, f"{out[-1].content}\n\n{m.content}")
        else:
            out.append(m)
    return out


@dataclass
class Episode:
    problem: Problem
    initiator: Speaker = "student"
    turns: list[Turn] = field(default_factory=list)
    ended_by_tutor: bool = False
    early_end_attempts: int = 0  # end tokens ignored by EpisodeConfig.min_student_replies_to_end
    final_attempts: list[str] = field(default_factory=list)
    tutor_steps: list[TutorStep] = field(default_factory=list)
    # "paper": the paper's tutor prompt with the problem in it; "harness": the app's prompt,
    # where the problem only arrives in the student's opener (harness.py).
    system_mode: str = "paper"
    # A scripted student (simulator.py): persona, opener style, per-turn intents. None = the
    # paper's plain student prompt.
    script: StudentScript | None = None
    # Private notes for a *teacher* model generating training data (e.g. its own step-by-step
    # solution and tutoring rules). Shown only while generating, never in training samples.
    tutor_private: str = ""

    def tutor_view(
        self, context_turns: int | None = None, *, private: bool = False
    ) -> list[Message]:
        """The tutor sees itself as the assistant; this is what the trainer optimizes."""
        turns = self.turns if context_turns is None else self.turns[:context_turns]
        system = tutor_system(self.system_mode, self.problem.question)
        if private and self.tutor_private:
            system = f"{system}\n\n{self.tutor_private}"
        msgs = [Message("system", system)]
        msgs += [Message("assistant" if t.speaker == "tutor" else "user", t.content) for t in turns]
        return msgs

    def student_view(self, *, scripted: bool = True) -> list[Message]:
        """The student's chat. A scripted student's system prompt carries its next intent."""
        if scripted and self.script is not None:
            student_turns = sum(t.speaker == "student" for t in self.turns)
            system = self.script.system(
                self.problem.question, student_turns, stage=self.problem.level
            )
        else:
            system = STUDENT_SYSTEM.format(problem=self.problem.question)
        msgs = [Message("system", system)]
        msgs += [
            Message("assistant" if t.speaker == "student" else "user", t.content)
            for t in self.turns
        ]
        # Some chat templates (Gemma) need a user turn first; the paper's setup is left as it was.
        if (self.script is not None or self.system_mode == "harness") and (
            len(msgs) == 1 or msgs[1].role == "assistant"
        ):
            msgs.insert(1, Message("user", STUDENT_CUE))
            msgs = _alternate(msgs)
        return msgs

    def final_prompt(self) -> list[Message]:
        """The post-dialog test always uses the plain student, so a persona that refuses to
        work (answer_seeker, adversarial) still shows what the dialogue taught."""
        msgs = self.student_view(scripted=False) + [Message("user", STUDENT_FINAL)]
        # When the tutor had the last word, the test prompt follows it as a second user turn;
        # Gemma's template refuses that, so join the two (the paper's setup is left as it was).
        if self.script is not None or self.system_mode == "harness":
            msgs = _alternate(msgs)
        return msgs

    def transcript(self) -> str:
        """The judges' format, as in the paper's judge examples ("- Student: ...")."""
        names = {"tutor": "Teacher", "student": "Student"}
        return "\n".join(f"- {names[t.speaker]}: {t.content}" for t in self.turns)

    def student_replies(self) -> int:
        """Student messages that answer a tutor message (the opener doesn't count)."""
        return sum(
            t.speaker == "student" and any(u.speaker == "tutor" for u in self.turns[:i])
            for i, t in enumerate(self.turns)
        )

    def to_dict(self) -> dict:
        return {
            "problem": vars(self.problem),
            "initiator": self.initiator,
            "turns": [vars(t) for t in self.turns],
            "ended_by_tutor": self.ended_by_tutor,
            "early_end_attempts": self.early_end_attempts,
            "final_attempts": self.final_attempts,
            "tutor_steps": [vars(s) for s in self.tutor_steps],
            "system_mode": self.system_mode,
            "student_script": self.script.to_dict() if self.script else None,
        }


def tutor_prompt_text(tokenizer, messages: Sequence[Message], *, enable_thinking=False) -> str:
    """The tutor's prompt as text, with Qwen3.5's chat template (used in training and serving).

    Qwen3.5's template refuses a prompt with no user message ("No user query found"), which is
    the tutor's first turn when it opens the dialogue. Then a placeholder user message is
    rendered and its block cut out, leaving system + generation prompt.
    """
    chat = [{"role": m.role, "content": m.content} for m in messages]
    placeholder = "\x00tutor-opens\x00"
    no_user = not any(m["role"] == "user" for m in chat)
    if no_user:
        chat.append({"role": "user", "content": placeholder})
    text = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    if no_user:
        block = f"<|im_start|>user\n{placeholder}<|im_end|>\n"
        assert block in text, "unexpected chat template layout"
        text = text.replace(block, "")
    return text


def pre_dialog_prompt(problem: Problem) -> list[Message]:
    """The student's chain-of-thought attempt before any dialogue (paper Figure 9)."""
    return [Message("user", STUDENT_PRE_DIALOG.format(problem=problem.question))]


def pick_initiators(n_problems: int, cfg: EpisodeConfig, rng: random.Random) -> list[Speaker]:
    """One opener per problem: fixed by the config, or a fair coin flip for "random"."""
    if cfg.initiator in ("student", "tutor"):
        return [cfg.initiator] * n_problems
    if cfg.initiator != "random":
        raise ValueError(f"episode.initiator must be random, student or tutor: {cfg.initiator}")
    return [rng.choice(("student", "tutor")) for _ in range(n_problems)]


def run_episodes(
    problems: Sequence[Problem],
    tutor: ChatModel,
    student: ChatModel,
    cfg: EpisodeConfig,
    *,
    initiators: Sequence[Speaker] | None = None,
    final_student: ChatModel | None = None,
    scripts: Sequence[StudentScript | None] | None = None,
    private_notes: Sequence[str] | None = None,
) -> list[Episode]:
    """Roll out one dialogue per problem, in lockstep.

    `initiators` gives who opens each dialogue (default: the student, unless the config fixes
    it). `final_student` answers the post-dialog test (default: `student`); it exists so the
    final solutions can have a larger token budget than the chat turns. `scripts` gives each
    dialogue a scripted student (simulator.py). In the harness the student always opens.
    """
    if cfg.system_prompt == "harness":  # in the app the student always opens
        initiators = ["student"] * len(problems)
    elif initiators is None:
        initiators = [cfg.initiator if cfg.initiator == "tutor" else "student"] * len(problems)
    scripts = list(scripts) if scripts is not None else [None] * len(problems)
    episodes = [
        Episode(p, initiator=who, system_mode=cfg.system_prompt, script=sc, tutor_private=note)
        for p, who, sc, note in zip(
            problems, initiators, scripts, private_notes or [""] * len(problems), strict=True
        )
    ]
    open_eps = list(episodes)
    truncated = getattr(tutor, "was_truncated", None)
    for turn_index in range(cfg.max_turns):
        if not open_eps:
            break
        # Each dialogue alternates from its own opener; group this turn's speakers.
        for speaker in ("student", "tutor"):
            due = [ep for ep in open_eps if _speaker_at(ep, turn_index) == speaker]
            if not due:
                continue
            if speaker == "student":
                replies = generate_many(student, [ep.student_view() for ep in due])
                for ep, reply in zip(due, replies, strict=True):
                    ep.turns.append(Turn("student", reply[0]))
                continue
            views = [ep.tutor_view(private=True) for ep in due]
            replies = generate_many(tutor, views)
            for ep, view, reply in zip(due, views, replies, strict=True):
                raw = reply[0]
                cut = bool(truncated(view, raw)) if truncated else False
                ep.tutor_steps.append(TutorStep(len(ep.turns), raw, cut))
                if END_TOKEN in raw and ep.student_replies() < cfg.min_student_replies_to_end:
                    # Too early: the student hasn't answered yet. Keep talking, count it.
                    ep.early_end_attempts += 1
                    ep.turns.append(Turn("tutor", raw.replace(END_TOKEN, "").strip() or "..."))
                elif END_TOKEN in raw:
                    content = raw.replace(END_TOKEN, "").strip()
                    if content:
                        ep.turns.append(Turn("tutor", content))
                    ep.ended_by_tutor = True
                else:
                    ep.turns.append(Turn("tutor", raw))
        open_eps = [ep for ep in open_eps if not ep.ended_by_tutor]

    # Post-dialog test: the student solves alone, with the conversation in context.
    finals = generate_many(
        final_student or student,
        [ep.final_prompt() for ep in episodes],
        n=cfg.student_final_attempts,
    )
    for ep, attempts in zip(episodes, finals, strict=True):
        ep.final_attempts = list(attempts)
    return episodes


def _speaker_at(episode: Episode, turn_index: int) -> Speaker:
    other: Speaker = "tutor" if episode.initiator == "student" else "student"
    return episode.initiator if turn_index % 2 == 0 else other


def run_episode(
    problem: Problem, tutor: ChatModel, student: ChatModel, cfg: EpisodeConfig
) -> Episode:
    return run_episodes([problem], tutor, student, cfg)[0]
