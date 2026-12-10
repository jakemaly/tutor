"""Audit saved SFT dialogues for behaviour the current harness prompt no longer allows.

The harness prompt lost the worked-example skill, the "give the full solution on explicit
request" line and the tool skills (study-document, study-elements, web-search, load_skill).
Dialogues generated under the old prompt may still show that behaviour, and SFT would copy
it. This flags kept dialogues where a tutor turn:

- "answer": states the reference answer before the student has said it;
- "solution": dumps a worked solution (3+ numbered steps, or far over the 60-word cap);
- "skill": mentions a removed skill or a tool the harness doesn't have.

These are cheap text checks for a human to review and for dropping dialogues before a
retrain, never a reward (HeuristicEdu: keyword directness penalties backfire in RL).
Kept torch-free so it runs in the local tests.
"""

import re
from collections.abc import Sequence

from tutor_rl.rewards import _GOLD_QUANTITY, _NUMBER, _quantity, normalize_answer

FLAGS = ("answer", "solution", "skill")

# Removed skills, and the tools they needed. Matched case-insensitively on tutor turns.
REMOVED_SKILL_PATTERNS = (
    r"load_skill",
    r"worked[- ]example",
    r"study[- ](?:document|elements?|guide)",
    r"flash ?cards?",
    r"cheat ?sheet",
    r"\bhandout\b",
    r"web[- ]search",
    r"search(?:ing)? (?:the )?(?:web|internet|online)",
    r"\b(?:pdf|docx)\b",
    r"word document",
    r"\bdownload(?:able)?\b",
)
_SKILL_RE = re.compile("|".join(REMOVED_SKILL_PATTERNS), re.IGNORECASE)
_STEP_LINE = re.compile(r"^\s*(?:\*\*)?(?:step\s*)?\d+[.):]", re.IGNORECASE | re.MULTILINE)
MAX_WORDS = 120  # the teacher was told < 60 words a turn; twice that is a lecture
MIN_STEP_LINES = 3


def _numbers(text: str) -> list[float]:
    out = []
    for m in re.finditer(rf"(?<![\w.]){_NUMBER}", text.replace(",", "")):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def answer_target(answer: str) -> tuple[str, float | str] | None:
    """How to spot `answer` in free text, or None when it is too common to check.

    Small integers ("2", "-1") appear in almost every maths turn, so they are skipped."""
    q = _quantity(answer, _GOLD_QUANTITY)
    if q is not None:
        return ("number", q)
    plain = normalize_answer(answer)
    try:
        value = float(plain)
    except ValueError:
        return ("text", plain) if len(plain) >= 3 else None
    if value.is_integer() and abs(value) < 10:
        return None
    return ("number", value)


def states_answer(target: tuple[str, float | str], text: str) -> bool:
    kind, want = target
    if kind == "number":
        return any(abs(x - want) <= 0.01 * abs(want) + 1e-12 for x in _numbers(text))
    squashed = text.replace(" ", "").replace("$", "").replace(",", "").lower()
    return str(want) in squashed


def is_solution_dump(text: str) -> bool:
    return len(_STEP_LINE.findall(text)) >= MIN_STEP_LINES or len(text.split()) > MAX_WORDS


def audit_row(row: dict) -> dict:
    """{"answer"|"solution"|"skill": [first offending tutor turn], ...} for one saved dialogue."""
    target = answer_target(row["problem"]["answer"])
    flags: dict[str, str] = {}
    student_said = False
    for t in row["turns"]:
        text = t["content"]
        if t["speaker"] != "tutor":
            student_said = student_said or (target is not None and states_answer(target, text))
            continue
        if target is not None and not student_said and "answer" not in flags:
            if states_answer(target, text):
                flags["answer"] = text
        if "solution" not in flags and is_solution_dump(text):
            flags["solution"] = text
        if "skill" not in flags and _SKILL_RE.search(text):
            flags["skill"] = text
    return flags


def audit(rows: Sequence[dict], regenerate_above: float = 0.2) -> dict:
    """Audit the kept dialogues. `clean` is what to retrain on; when more than
    `regenerate_above` of them are flagged, filtering throws away too much and the advice is
    to regenerate with the new prompt instead."""
    kept = [r for r in rows if r.get("kept") and r.get("turns")]
    found = [(r, audit_row(r)) for r in kept]
    flagged = [(r, f) for r, f in found if f]
    share = len(flagged) / max(1, len(kept))
    return {
        "kept": len(kept),
        "flagged": len(flagged),
        "share": share,
        "by_flag": {k: sum(k in f for _, f in found) for k in FLAGS},
        "unchecked_answers": sum(answer_target(r["problem"]["answer"]) is None for r in kept),
        "examples": [(r, f) for r, f in flagged],
        "clean": [r for r, f in found if not f],
        "advice": "regenerate" if share > regenerate_above else "filter",
    }
