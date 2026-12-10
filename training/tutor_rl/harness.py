"""The consumer app's system prompt, so the notebooks train and test the tutor where it runs.

`harness_system_prompt.txt` is the prompt the app's LangGraph chat node sends, rendered from
the `dev` branch at bb635992 (backend/app/tutor_prompt.py + skills.build_system_prompt with
the preloaded socratic-questioning skill). It leaves out the tool definitions and the
citation/study-element paragraphs (training has no tools), and these skills:
- study-document, study-elements, web-search and the load_skill instruction: they need tools;
- worked-example, and socratic-questioning's "give the full solution on request" line: they
  contradict the base prompt's "never reveal the answer", which the reward enforces.
Re-render it when the app prompt changes (see training/notebooks/README.md).

In the app the problem is not in the system prompt ("See the student's message."): the
student pastes it. So in harness mode the student always opens, and the opener carries the
problem, often messily (see `simulator.py`).
"""

from pathlib import Path

from tutor_rl.prompts import TUTOR_SYSTEM

HARNESS_SYSTEM = (
    (Path(__file__).with_name("harness_system_prompt.txt")).read_text(encoding="utf-8").strip()
)

SYSTEM_MODES = ("paper", "harness")


def tutor_system(mode: str, problem: str) -> str:
    """The tutor's system prompt: the paper's (problem filled in) or the app's (no problem)."""
    if mode == "paper":
        return TUTOR_SYSTEM.format(problem=problem)
    if mode == "harness":
        return HARNESS_SYSTEM
    raise ValueError(f"system prompt mode must be one of {SYSTEM_MODES}, got {mode!r}")
