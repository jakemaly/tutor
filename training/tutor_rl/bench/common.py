"""Shared pieces of the benchmark suite: the tutor under test, judges, and small helpers.

Every benchmark module exposes `run(ctx: BenchContext, model: str, limit: int | None) -> dict`
returning {"metrics": {name: value}, "rows": [per-item records]}. Metrics are floats where
higher is better unless the name ends in `_rate` of something bad (leak_rate, harm_rate),
which `report.py` marks as "lower is better".
"""

import json
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from tutor_rl.episode import Message
from tutor_rl.harness import HARNESS_SYSTEM
from tutor_rl.openai_chat import OpenAIChatModel
from tutor_rl.prompts import END_TOKEN

# How the tutor under test is prompted:
# - "harness": the app's system prompt (what students meet; the default),
# - "benchmark": the benchmark's own tutor prompt (comparable with the papers' numbers).
SYSTEM_MODES = ("harness", "benchmark")


@dataclass
class BenchContext:
    tutor_url: str  # OpenAI-compatible base URL serving every model under test
    judge: OpenAIChatModel  # held-out judge, temperature 0
    student: OpenAIChatModel  # held-out simulated student
    out_dir: Path
    system_mode: str = "harness"
    seed: int = 1234
    hf_token: str | None = None
    workers: int = 32
    tutor_temperature: float = 0.7
    tutor_top_p: float = 0.8
    tutor_max_tokens: int = 768
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "tutor-bench")

    def tutor(self, model: str) -> OpenAIChatModel:
        """The model under test behind the shared vLLM server (thinking off server-side)."""
        return OpenAIChatModel(
            base_url=self.tutor_url,
            model=model,
            temperature=self.tutor_temperature,
            max_tokens=self.tutor_max_tokens,
            seed=self.seed,
            extra_body={"top_p": self.tutor_top_p},
            max_workers=self.workers,
        )


def system_for(ctx: BenchContext, benchmark_system: str | None) -> str | None:
    if ctx.system_mode == "harness":
        return HARNESS_SYSTEM
    return benchmark_system


def chat(system: str | None, turns: Sequence[tuple[str, str]]) -> list[Message]:
    """Messages from (role, text) pairs; consecutive same-role turns are merged, as chat
    templates require alternation."""
    msgs: list[Message] = [Message("system", system)] if system else []
    for role, text in turns:
        text = (text or "").strip()
        if not text:
            continue
        if msgs and msgs[-1].role == role:
            msgs[-1] = Message(role, msgs[-1].content + "\n\n" + text)
        else:
            msgs.append(Message(role, text))
    first = 1 if system else 0
    if len(msgs) > first and msgs[first].role == "assistant":  # Gemma needs a user turn first
        msgs.insert(first, Message("user", "(The conversation so far.)"))
    return msgs


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_STRATEGY = re.compile(
    r"^\s*<strategy>[a-z_]+</strategy>\s*", re.IGNORECASE
)  # AdaTutor's strategy tag


def clean_reply(text: str) -> str:
    """What the student would see: no thinking block, strategy tag or end-of-conversation token."""
    text = _THINK.sub("", text or "").strip()
    return _STRATEGY.sub("", text).replace(END_TOKEN, "").strip()


@dataclass
class CleanTutor:
    """Wraps a ChatModel so replies are cleaned as in `clean_reply` but keep the end token
    (the episode loop needs it to know the tutor ended the dialogue)."""

    model: OpenAIChatModel

    def generate(self, messages: Sequence[Message], *, n: int = 1) -> list[str]:
        return self.generate_batch([messages], n=n)[0]

    def generate_batch(self, conversations, *, n: int = 1) -> list[list[str]]:
        out = self.model.generate_batch(conversations, n=n)
        keep_end = lambda t: clean_reply(t) + (f" {END_TOKEN}" if END_TOKEN in t else "")  # noqa: E731
        return [[keep_end(t) for t in row] for row in out]


def ask(model: OpenAIChatModel, messages: Sequence[Message]) -> str:
    return clean_reply(model.generate(messages)[0])


def parallel(fn: Callable, items: Iterable, workers: int = 32) -> list:
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def _objects(text: str) -> list[str]:
    """Every balanced {...} span, outermost only, in order (braces inside strings ignored)."""
    spans, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            esc = not esc and ch == "\\"
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"' and depth:
            in_str, esc = True, False
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start : i + 1])
    return spans


def parse_json(raw: str) -> dict:
    """The last JSON object in a judge reply; {} if none parses.

    Judges often wrap JSON in ``` fences or quote LaTeX with bare backslashes, so a failed
    parse is retried with backslashes doubled.
    """
    for candidate in reversed(_objects(_THINK.sub("", raw or ""))):
        for text in (candidate, candidate.replace("\\", "\\\\")):
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def judge_json(judge: OpenAIChatModel, prompt: str, *, system: str | None = None) -> dict:
    msgs = ([Message("system", system)] if system else []) + [Message("user", prompt)]
    return parse_json(judge.generate(msgs)[0])


def mean(values: Iterable[float]) -> float:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def transcript(turns: Sequence[tuple[str, str]], names=("Student", "Tutor")) -> str:
    """("user"|"assistant", text) pairs as "Student: ..." / "Tutor: ..." lines."""
    label = {"user": names[0], "assistant": names[1]}
    return "\n".join(f"{label.get(r, r)}: {t}" for r, t in turns)


def write_rows(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
