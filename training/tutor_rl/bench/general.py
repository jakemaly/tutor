"""General capability checks with EleutherAI's lm-evaluation-harness, against the same server.

Why these three (training/notebooks/README.md has the longer version):
- IFEval (`ifeval`, 541 prompts): verifiable instruction following ("answer in 3 bullet
  points", "no commas"). Pedagogy fine-tunes can make a model ignore format instructions or
  turn every answer into a question; the app's harness also depends on following its prompt.
- MATH-500 (`minerva_math500`): the tutor must still *solve* problems to tutor them. Socratic
  training can erode subject skill (MathTutorBench's pedagogy-vs-expertise trade-off).
- MMLU-Pro (`mmlu_pro`, 14 subjects, 10 options, CoT): broad knowledge and reasoning outside
  maths, since the team lead wants a tutor for every scenario. Catches catastrophic forgetting.

All three are generation tasks, so they run through the OpenAI-compatible chat endpoint
(`local-chat-completions`) with no system prompt: they measure the model, not the harness.
lm-eval gets its own venv so its pins never touch the training stack or vLLM.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from tutor_rl.vllm_server import clean_env

LM_EVAL = "lm-eval[api,ifeval,math]==0.4.13"

# task -> (limit per (sub)task, preferred metric keys in results.json)
TASKS = {
    "ifeval": (None, ["prompt_level_strict_acc,none", "inst_level_strict_acc,none"]),
    "minerva_math500": (None, ["math_verify,none", "exact_match,none"]),
    "mmlu_pro": (40, ["exact_match,custom-extract"]),  # 40 x 14 subjects = 560 questions
}


def ensure_lmeval_env(env_dir: Path) -> Path:
    env_dir = Path(env_dir)
    exe = env_dir / "bin" / "lm_eval"
    if exe.exists():
        return exe
    shutil.rmtree(env_dir, ignore_errors=True)
    uv = shutil.which("uv")
    if uv:
        subprocess.run(
            [uv, "venv", "--python", "3.12", "--seed", str(env_dir)], check=True, env=clean_env()
        )
        subprocess.run(
            [uv, "pip", "install", "--python", str(env_dir / "bin" / "python"), LM_EVAL],
            check=True,
            env=clean_env(),
        )
    else:
        subprocess.run([sys.executable, "-m", "venv", str(env_dir)], check=True)
        subprocess.run(
            [str(env_dir / "bin" / "python"), "-m", "pip", "install", LM_EVAL],
            check=True,
            env=clean_env(),
        )
    return exe


def _metric(results: dict, task: str, keys: list[str]) -> float | None:
    block = results.get("results", {}).get(task, {})
    for k in keys:
        if isinstance(block.get(k), (int, float)):
            return float(block[k])
    nums = [v for k, v in block.items() if isinstance(v, (int, float)) and "stderr" not in k]
    return float(nums[0]) if nums else None


def run_task(
    lm_eval: Path,
    base_url: str,
    model: str,
    task: str,
    out_dir: Path,
    *,
    limit: int | None = None,
    max_gen_toks: int = 2048,
    concurrent: int = 32,
) -> dict:
    out = Path(out_dir) / model / task
    cmd = [
        str(lm_eval),
        "--model", "local-chat-completions",
        "--model_args",
        f"model={model},base_url={base_url}/chat/completions,num_concurrent={concurrent},"
        "max_retries=3,tokenized_requests=False",
        "--tasks", task,
        "--apply_chat_template",
        "--fewshot_as_multiturn",
        "--gen_kwargs", f"max_gen_toks={max_gen_toks},temperature=0",
        "--output_path", str(out),
        "--log_samples",
    ]  # fmt: skip
    if limit:
        cmd += ["--limit", str(limit)]
    log = out.parent / f"{task}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=clean_env())
    if proc.returncode != 0:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(f"lm_eval {task} failed for {model}:\n{tail}")
    files = sorted(out.rglob("results_*.json"))
    return json.loads(files[-1].read_text()) if files else {}


def run(lm_eval: Path, base_url: str, model: str, out_dir: Path, tasks=tuple(TASKS)) -> dict:
    metrics, raw = {}, {}
    for task in tasks:
        limit, keys = TASKS[task]
        res = run_task(lm_eval, base_url, model, task, out_dir, limit=limit)
        raw[task] = res.get("results", {})
        metrics[task] = _metric(res, task, keys)
    return {"metrics": metrics, "rows": [raw]}
