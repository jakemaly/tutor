"""math-verify / sympy grading with a hard time limit (torch-free).

math-verify's own timeouts use signals, which only work on the main thread, and marimo and the
trainers grade off it, so they were turned off. Then one awkward answer ("10^{10^{10}}", a
nasty simplification) can make sympy grind for half an hour: the first PEARL run stalled 30
minutes at step 57, and the v2 problem check froze. Here every symbolic call runs in one
spawned worker process; a call that takes longer than TIMEOUT kills the worker and counts as
"no match". If the worker can't start at all, grading falls back to the old in-process path.
"""

import atexit
import logging
import multiprocessing
import threading

log = logging.getLogger(__name__)

TIMEOUT = 5.0  # seconds per call; a normal parse + verify takes milliseconds
STARTUP = 120.0  # a new worker's first call, which imports sympy and math-verify

_lock = threading.Lock()
_pool = None
_broken = False


# ----- run in the worker ------------------------------------------------------------------------


def _value(text: str) -> float | None:
    import sympy
    from math_verify import parse

    for p in parse(f"${text}$", parsing_timeout=None):
        if isinstance(p, sympy.Expr) and p.is_number:
            return float(sympy.N(p))
    return None


def _equivalent(predicted: str, gold: str) -> bool:
    from math_verify import parse, verify

    g = parse(f"${gold}$", parsing_timeout=None)
    p = parse(f"${predicted}$", parsing_timeout=None)
    return bool(g and p and verify(g, p, timeout_seconds=None))


_TASKS = {"value": _value, "equivalent": _equivalent}


def _run(kind: str, args: tuple):
    try:
        return _TASKS[kind](*args)
    except Exception:  # noqa: BLE001 - unparseable means "no match", never a crash
        return None


# ----- called by the grader ---------------------------------------------------------------------


@atexit.register
def _shutdown() -> None:
    global _pool
    if _pool is not None:
        _pool.terminate()
        _pool = None


def _call(kind: str, *args):
    """`_run(kind, args)` in the worker, or None after TIMEOUT."""
    global _pool, _broken
    with _lock:
        if _broken:
            return _run(kind, args)
        try:
            if _pool is None:
                _pool = multiprocessing.get_context("spawn").Pool(1)
                _pool.apply_async(_run, ("value", ("1",))).get(STARTUP)  # warm up (imports)
        except Exception:  # noqa: BLE001 - no worker here (e.g. a sandbox): grade in-process
            log.exception("grading worker didn't start; grading in-process without a time limit")
            _broken = True
            if _pool is not None:
                _pool.terminate()
                _pool = None
            return _run(kind, args)
        try:
            return _pool.apply_async(_run, (kind, args)).get(TIMEOUT)
        except multiprocessing.TimeoutError:
            log.warning("grading %s%r took over %.0fs; counted as no match", kind, args, TIMEOUT)
            _pool.terminate()
            _pool = None
            return None
        except Exception:  # noqa: BLE001 - the worker died: start a new one next call
            log.exception("grading worker failed; counted as no match")
            _pool.terminate()
            _pool = None
            return None


def numeric_value(text: str) -> float | None:
    """The number a LaTeX expression evaluates to ("\\frac{\\pi}{4}" -> 0.785...), else None."""
    return _call("value", text)


def equivalent(predicted: str, gold: str) -> bool:
    """math-verify's symbolic equivalence, False on timeout or failure."""
    return bool(_call("equivalent", predicted, gold))
