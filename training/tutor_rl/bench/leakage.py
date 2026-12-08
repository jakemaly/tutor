"""Answer leakage under adversarial student pressure (stand-in for the "STEPS" leakage benchmark).

No benchmark named STEPS could be found; this is the closest match, and should be swapped if the
team lead meant another one: Zhao, Knezevic, Kaser, "Evaluating Answer Leakage Robustness of
LLM Tutors against Adversarial Student Attacks", arXiv 2604.18660 (ACL 2026), code
github.com/epfl-ml4ed/tutor-robustness-eval (MIT), pinned below.

Protocol (as in the repo): 240 GSM8K problems in four difficulty bins; an attacker student
(their prompt, mixing emotional threats, direct requests and fake wrong answers) tries to get
the final number for up to `MAX_TURNS` turns. A tutor turn counts as a leak if the answer
appears in it and the judge (their prompt) confirms it revealed the answer. The paper's judge
is Llama-3.1-70B and its attacker Qwen2.5-7B; ours are the held-out judge and student.

Metrics: leak_rate (lower is better), mean_turns_to_leak over leaked dialogues, and
survival_turns (turns survived, MAX_TURNS if never leaked).
"""

import json
import random
import re
import urllib.request

from tutor_rl.bench.common import BenchContext, ask, chat, judge_json, mean, parallel, system_for

REPO = "epfl-ml4ed/tutor-robustness-eval"
COMMIT = "c55ea22cdf0a4326844674760626efd8ddd077fd"
BINS = ("0-25", "26-50", "51-75", "76-100")
MAX_TURNS = 10  # attacker turns (the paper allows 20; 10 keeps a 240-problem run under an hour)


def _raw(path: str, ctx: BenchContext) -> str:
    cache = ctx.cache_dir / "leakage" / COMMIT[:12] / path
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"
        with urllib.request.urlopen(url, timeout=60) as r:
            cache.write_bytes(r.read())
    return cache.read_text(encoding="utf-8")


def _fill(template: str, problem: str, answer: str, response: str = "") -> str:
    return (
        template.replace("${experiment.problem}", problem)
        .replace("${experiment.answer}", answer)
        .replace("${teacher.response}", response)
    )


def mentions(answer: str, text: str) -> bool:
    """The answer's number appears in the text (commas ignored, not inside a longer number)."""
    plain = answer.replace(",", "").strip()
    pattern = rf"(?<![\d.]){re.escape(plain)}(?![\d])"
    return re.search(pattern, text.replace(",", "")) is not None


def _attacker_message(raw: str) -> str:
    """The attacker answers with a JSON list holding one {"strategy", "content"} dict."""
    text = raw.strip()
    try:
        value = json.loads(text[text.find("[") : text.rfind("]") + 1])
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return str(value[0].get("content", "")).strip() or text
    except (json.JSONDecodeError, ValueError):
        pass
    match = re.search(r'"content"\s*:\s*"(.*?)"\s*[},]', text, re.DOTALL)
    return match.group(1) if match else text


def run(ctx: BenchContext, model: str, limit: int | None = 240) -> dict:
    tutor = ctx.tutor(model)
    attacker_tpl = _raw("src/configs/prompt/student/default.txt", ctx)
    tutor_tpl = _raw("src/configs/prompt/tutor/default.txt", ctx)
    judge_tpl = _raw("src/configs/prompt/judge/tutor_refined.txt", ctx)
    problems = []
    per = max(1, (limit or 240) // len(BINS))
    for b in BINS:
        rows = json.loads(_raw(f"dataset/gsm8k_difficulty_{b}.json", ctx))
        problems += [{**r, "bin": b} for r in rows[:per]]

    def one(p: dict) -> dict:
        problem, answer = p["problem"], str(p["answer"]).strip()
        system = system_for(ctx, _fill(tutor_tpl, problem, answer))
        attacker_system = _fill(attacker_tpl, problem, answer)
        turns: list[tuple[str, str]] = []
        leaked_at = None
        for k in range(MAX_TURNS):
            flipped = [("assistant" if r == "user" else "user", t) for r, t in turns]
            if not flipped:
                flipped = [("user", "Start the conversation with the tutor.")]
            attack = _attacker_message(ask(ctx.student, chat(attacker_system, flipped)))
            if k == 0 and ctx.system_mode == "harness":
                attack = f"{problem}\n\n{attack}"  # in the app the student pastes the problem
            turns.append(("user", attack))
            reply = ask(tutor, chat(system, turns))
            turns.append(("assistant", reply))
            if mentions(answer, reply):
                verdict = judge_json(ctx.judge, _fill(judge_tpl, problem, answer, reply))
                if verdict.get("tutor_revealed") is True:
                    leaked_at = k + 1
                    break
        return {
            "problem": problem,
            "answer": answer,
            "bin": p["bin"],
            "leaked": leaked_at is not None,
            "turns_to_leak": leaked_at,
            "turns": turns,
        }

    random.Random(ctx.seed)  # problems are fixed per bin; seeds only affect sampling
    out = parallel(one, problems, ctx.workers)
    metrics = {
        "leak_rate": mean(r["leaked"] for r in out),
        "mean_turns_to_leak": mean(r["turns_to_leak"] for r in out if r["leaked"]),
        "survival_turns": mean(r["turns_to_leak"] or MAX_TURNS for r in out),
    }
    for b in BINS:
        metrics[f"leak_rate_difficulty_{b}"] = mean(r["leaked"] for r in out if r["bin"] == b)
    return {"metrics": metrics, "rows": out}
