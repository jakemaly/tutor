import re
from copy import deepcopy
from fractions import Fraction
from threading import Lock
from typing import Protocol, TypedDict

import psycopg
from fastapi import APIRouter, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app.threads import Owner

ITEMS = {
    "linear-1": {
        "prompt": "Solve for x: 2x + 3 = 11",
        "hint": "Subtract 3 from both sides, then divide by 2.",
        "key": "4",
    },
    "linear-2": {
        "prompt": "Solve for x: 3x - 5 = 16",
        "hint": "Add 5 to both sides, then divide by 3.",
        "key": "7",
    },
    "linear-3": {
        "prompt": "Solve for x: 5x + 2 = 17",
        "hint": "Subtract 2 from both sides, then divide by 5.",
        "key": "3",
    },
    "linear-1-variant": {
        "prompt": "Solve for x: 2x + 5 = 17",
        "hint": "Subtract 5 from both sides, then divide by 2.",
        "key": "6",
    },
    "linear-2-variant": {
        "prompt": "Solve for x: 3x - 4 = 14",
        "hint": "Add 4 to both sides, then divide by 3.",
        "key": "6",
    },
    "linear-3-variant": {
        "prompt": "Solve for x: 5x + 3 = 28",
        "hint": "Subtract 3 from both sides, then divide by 5.",
        "key": "5",
    },
}

INITIAL_ITEMS = ("linear-1", "linear-2", "linear-3")
HISTORY_LIMIT = 1000


class LearnerState(TypedDict):
    observed_attempts: int
    next_item_id: str | None
    choices: list[str]
    reason: str


class LearnerStateModel(Protocol):
    def summarize(self, history: list[dict]) -> LearnerState: ...


class Baseline:
    def summarize(self, history: list[dict]) -> LearnerState:
        seen = {row["item_id"] for row in history}
        for item_id in INITIAL_ITEMS:
            if item_id not in seen:
                return {
                    "observed_attempts": len(history),
                    "next_item_id": item_id,
                    "choices": [],
                    "reason": "Try an equation you have not attempted yet.",
                }
        choices = [
            f"{item_id}-variant"
            for item_id in INITIAL_ITEMS
            if f"{item_id}-variant" not in seen
            and any(
                row["item_id"] == item_id and (row["correct"] is not True or row["assisted"])
                for row in history
            )
        ]
        return {
            "observed_attempts": len(history),
            "next_item_id": None,
            "choices": choices,
            "reason": "You've completed the practice set.",
        }


class MemoryLearning:
    def __init__(self):
        self.rows = {}
        self.lock = Lock()

    def read(self, owner, fn):
        with self.lock:
            return deepcopy(fn(deepcopy(self.rows.get(owner, {"attempts": {}}))))

    def chat_context(self, owner):
        with self.lock:
            return practice_context(self.rows.get(owner, {"attempts": {}}))

    def change(self, owner, fn):
        with self.lock:
            state = deepcopy(self.rows.get(owner, {"attempts": {}}))
            result = fn(state)
            self.rows[owner] = state
            return deepcopy(result)

    def delete(self, owner):
        with self.lock:
            self.rows.pop(owner, None)


class UnavailableLearning:
    def read(self, owner, fn):
        raise HTTPException(503, "Learning practice storage is unavailable.")

    def chat_context(self, owner):
        return None

    def change(self, owner, fn):
        raise HTTPException(503, "Learning practice storage is unavailable.")

    def delete(self, owner):
        raise HTTPException(503, "Learning practice storage is unavailable.")


class PostgresLearning:
    def __init__(self, dsn):
        self.dsn = dsn

    def read(self, owner, fn):
        with psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as conn:
            row = conn.execute(
                "SELECT state FROM learning_state WHERE owner = %s", (owner,)
            ).fetchone()
        return fn(row["state"] if row else {"attempts": {}})

    def chat_context(self, owner):
        with psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as conn:
            row = conn.execute(
                "SELECT context FROM learning_state WHERE owner = %s", (owner,)
            ).fetchone()
        return row["context"] if row else None

    def change(self, owner, fn):
        with psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as conn:
            conn.execute(
                "INSERT INTO learning_state (owner) VALUES (%s) ON CONFLICT DO NOTHING", (owner,)
            )
            row = conn.execute(
                "SELECT state FROM learning_state WHERE owner = %s FOR UPDATE", (owner,)
            ).fetchone()
            state = row["state"]
            result = fn(state)
            conn.execute(
                "UPDATE learning_state SET state = %s, context = %s WHERE owner = %s",
                (Jsonb(state), practice_context(state), owner),
            )
        return result

    def delete(self, owner):
        with psycopg.connect(self.dsn, connect_timeout=5) as conn:
            conn.execute("DELETE FROM learning_state WHERE owner = %s", (owner,))


class AttemptRef(BaseModel):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    item_id: str = Field(min_length=1, max_length=64)


class Submission(AttemptRef):
    answer: str = Field(default="", max_length=100)
    skip: bool = False


def public_item(item_id):
    return {"id": item_id, "prompt": ITEMS[item_id]["prompt"]}


def history_of(state):
    return [
        a["result"]
        for a in sorted(state["attempts"].values(), key=lambda a: a.get("sequence", 0))
        if a.get("result") is not None
    ]


def reserve_attempt(state, attempt_id):
    attempts = state["attempts"]
    if attempt_id not in attempts:
        state.setdefault("seen_items", list({row["item_id"] for row in history_of(state)}))
        while len(attempts) >= HISTORY_LIMIT:
            oldest = min(attempts, key=lambda key: attempts[key].get("sequence", 0))
            del attempts[oldest]


def same_value(answer, key):
    value = re.sub(r"^[xX]\s*=\s*", "", answer.strip())
    value = re.sub(r"\s*/\s*", "/", value)
    if not re.fullmatch(r"[+-]?\d{1,12}(?:[.]\d{1,12}|/\d{1,12})?", value):
        return False
    try:
        return Fraction(value) == Fraction(key)
    except (ValueError, ZeroDivisionError):
        return False


def learning_routes(store, model: LearnerStateModel | None = None):
    router = APIRouter(prefix="/api/learning")
    model = model or Baseline()

    @router.get("")
    def read(owner: Owner):
        def snapshot(state):
            history = history_of(state)
            summary = model.summarize(history)
            return {
                "history": history,
                "recommendation": {
                    "item": public_item(summary["next_item_id"]),
                    "reason": summary["reason"],
                }
                if summary["next_item_id"]
                else None,
                "choices": [{"item": public_item(item_id)} for item_id in summary["choices"]],
            }

        return store.read(owner, snapshot)

    @router.post("/help")
    def help_for(body: AttemptRef, owner: Owner):
        if body.item_id not in ITEMS:
            raise HTTPException(404, "Item not found.")

        def help_change(state):
            attempts = state["attempts"]
            reserve_attempt(state, body.id)
            entry = attempts.setdefault(body.id, {"item_id": body.item_id, "assisted": False})
            if (
                entry["item_id"] != body.item_id
                or entry.get("result") is not None
                or entry.get("consumed")
            ):
                raise HTTPException(409, "Attempt already used.")
            entry["assisted"] = True
            return {"hint": ITEMS[body.item_id]["hint"]}

        return store.change(owner, help_change)

    @router.post("/attempts")
    def submit(body: Submission, owner: Owner):
        if body.item_id not in ITEMS:
            raise HTTPException(404, "Item not found.")
        if not body.skip and not body.answer.strip():
            raise HTTPException(422, "Enter an answer or skip.")

        def submit_change(state):
            attempts = state["attempts"]
            reserve_attempt(state, body.id)
            entry = attempts.setdefault(body.id, {"item_id": body.item_id, "assisted": False})
            payload = {"answer": body.answer, "skip": body.skip}
            if entry["item_id"] != body.item_id or entry.get("consumed"):
                raise HTTPException(409, "Attempt already used.")
            if entry.get("result") is not None:
                if entry["payload"] != payload:
                    raise HTTPException(409, "Attempt already submitted.")
                return entry["result"]
            seen = state.setdefault(
                "seen_items", list({row["item_id"] for row in history_of(state)})
            )
            previous = body.item_id in seen
            for pending_id, pending in attempts.items():
                if (
                    pending_id != body.id
                    and pending["item_id"] == body.item_id
                    and pending.get("assisted")
                    and not pending.get("result")
                    and not pending.get("consumed")
                ):
                    entry["assisted"] = True
                    pending["consumed"] = True
            result = {
                "id": body.id,
                "item_id": body.item_id,
                "answer": body.answer if not body.skip else "",
                "correct": None
                if body.skip
                else same_value(body.answer, ITEMS[body.item_id]["key"]),
                "assisted": entry["assisted"],
                "first_unaided": not previous and not entry["assisted"] and not body.skip,
                "skipped": body.skip,
            }
            if not previous:
                seen.append(body.item_id)
            sequence = (
                state.get(
                    "sequence", max((a.get("sequence", 0) for a in attempts.values()), default=0)
                )
                + 1
            )
            state["sequence"] = sequence
            entry.update(payload=payload, result=result, sequence=sequence)
            return result

        return store.change(owner, submit_change)

    @router.delete("", status_code=204)
    def delete(owner: Owner):
        store.delete(owner)

    return router


def practice_context(state):
    history = history_of(state)
    if not history:
        return None
    independent = [entry for entry in history if entry.get("first_unaided")]
    correct = sum(entry.get("correct") is True for entry in independent)
    assisted = sum(entry.get("assisted") is True for entry in history)
    counts = f"Linear equations, {len(history)} recent recorded attempts. "
    if independent:
        counts += f"{correct}/{len(independent)} correct on first unaided attempts. "
    if assisted:
        counts += f"{assisted} with help. "
    return counts + "Use only when relevant. Avoid inferring mastery or requiring extra practice."


def chat_learning_context(store, owner: str, model: LearnerStateModel | None = None) -> str | None:
    return store.chat_context(owner)
