# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface-hub==2.4.0",
#     "marimo",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    import json
    import os
    import random
    import shutil
    import subprocess
    import sys
    import tarfile
    import urllib.request
    from pathlib import Path

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    REPO = "jakemaly/tutor"
    DEFAULT_REF = "feature/tutor-training-notebooks"
    CONFIG = "adatutor"


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # AdaTutor · strategy selection (CPS) in the harness

    > **On hold: don't run this yet.** AdaTutor training is paused (the team lead will decide when, and may run them). The notebook stays so it is ready; the generate button only works after ticking *Run anyway* below.

    **Idea.** Teach the tutor to pick *which kind of help* to give next (hint, step scaffold, explanation, worked example, self-explanation prompt, contrastive feedback), chosen by what actually helps a simulated student, rather than by RL or a fixed style.

    | From | What we take |
    | --- | --- |
    | AdaTutor (arXiv 2610.34659) | Comparative Pedagogical Supervision: at each context the base tutor writes one reply per strategy; K simulated-student attempts score each; keep only a strictly best positive strategy; continue with ε = 0.5 exploration; SFT on "strategy + reply" (LoRA r 16, lr 2e-4, 3 epochs). Their CPS beat the best fixed strategy by +6.3 / +2.6 / +10.1 pp on GSM8K / SVAMP / ScienceQA. |
    | Educator review / Exp. 1–2 | The app's harness, students who paste messy attempts, and a **leak guard**: a reply that states the final answer is disqualified before scoring, because student-success scoring otherwise rewards leaking. |

    The strategy is emitted as `<strategy>NAME</strategy>` at the start of each reply so the app can strip it from the chat and keep it as LangGraph state (see `training/notebooks/adatutor-llm-kt.md`, which also covers LLM knowledge tracing as the next step).

    Problems: the same high school + university mix as the other notebooks (Big-Math school sources + WebInstruct-verified). Smoke: 16 problems, ~30 min. Full: 900 problems ≈ 3–4 h of data generation + ~1 h SFT.
    """)
    return


@app.cell
def _(mo):
    hf_token = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="Hugging Face token", full_width=True)
    repo_ref = mo.ui.text(value=DEFAULT_REF, label=f"{REPO} branch or commit", full_width=True)
    work_root = mo.ui.text(value=str(Path.home() / "tutor-exp"), label="Work directory", full_width=True)
    smoke = mo.ui.checkbox(True, label="Smoke run (16 problems, 10 SFT steps)")
    hub_org = mo.ui.text(value="socratictutor", label="Hugging Face org")
    mo.vstack([hf_token, repo_ref, work_root, mo.hstack([smoke, hub_org], justify="start")])
    return hf_token, hub_org, repo_ref, smoke, work_root


@app.cell
def _(mo, repo_ref, work_root):
    def _fetch_repo(ref: str, dest_root: Path) -> tuple[Path, str]:
        with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/commits/{ref}", timeout=30) as _r:
            _sha = json.loads(_r.read())["sha"]
        _dest = dest_root / f"tutor-{_sha[:12]}"
        if not (_dest / "training" / "tutor_rl").is_dir():
            _tmp = dest_root / f"tutor-{_sha[:12]}.tar.gz"
            urllib.request.urlretrieve(f"https://codeload.github.com/{REPO}/tar.gz/{_sha}", _tmp)
            with tarfile.open(_tmp) as _tf:
                _top = _tf.getnames()[0].split("/")[0]
                _tf.extractall(dest_root, filter="data")
            shutil.rmtree(_dest, ignore_errors=True)
            (dest_root / _top).rename(_dest)
            _tmp.unlink()
        return _dest, _sha

    _here = mo.notebook_dir()
    if _here is not None and (Path(_here).parent / "tutor_rl").is_dir():
        training_dir = Path(_here).parent
        repo_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=training_dir, capture_output=True, text=True).stdout.strip()
    else:
        Path(work_root.value).mkdir(parents=True, exist_ok=True)
        _repo, repo_commit = _fetch_repo(repo_ref.value.strip(), Path(work_root.value))
        training_dir = _repo / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    from tutor_rl.nb import install

    _versions = install()
    mo.md(f"Code `{training_dir}` @ `{repo_commit}` · packages `{_versions}`")
    return repo_commit, training_dir


@app.cell
def _(hf_token, hub_org, mo, smoke, training_dir, work_root):
    from tutor_rl.config import load_config
    from tutor_rl.cps import CPSConfig
    from tutor_rl.data import prepare_data, read_problems
    from tutor_rl.hub import HubSync

    if hf_token.value:
        os.environ["HF_TOKEN"] = hf_token.value
    cfg = load_config(training_dir / "configs" / f"{CONFIG}.toml")
    _c = cfg.raw["cps"]
    cps_cfg = CPSConfig(k=_c["k"], epsilon=_c["epsilon"], max_depth=_c["max_depth"], seed=cfg.seed)
    n_problems = 16 if smoke.value else _c["problems"]
    sft_cfg = {**cfg.raw["sft"], "seed": cfg.seed}
    if smoke.value:
        sft_cfg.update(max_steps=10, save_steps=5, eval_steps=5)
    run_name = cfg.run_name + ("-smoke" if smoke.value else "")
    run_dir = Path(work_root.value) / "outputs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _data = run_dir / "data"
    if not (_data / "manifest.json").exists():
        prepare_data(cfg, _data)
    pool = read_problems(_data / "train.jsonl")
    _token = os.environ.get("HF_TOKEN")
    hub = HubSync(f"{hub_org.value}/{run_name}", token=_token) if _token else None
    mo.md(f"Run `{run_name}` · up to {n_problems} problems from {len(pool)} high school + university train problems" + (f" · Hub [{hub.repo_id}]({hub.url})" if hub else ""))
    return cfg, cps_cfg, hub, n_problems, pool, run_dir, sft_cfg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A. Generate CPS examples

    Serves the **base** tutor (Qwen3.5-9B, thinking off, 40%) and the student (Llama-3.1-8B FP8, 30%). Problems the student already solves alone (2 of 4 attempts or more) are skipped, as AdaTutor tutors only unsolved contexts.
    """)
    return


@app.cell
def _(mo):
    on_hold_override = mo.ui.checkbox(False, label="Run anyway (AdaTutor is on hold)")
    gen_button = mo.ui.run_button(label="Start servers and generate")
    mo.hstack([on_hold_override, gen_button], justify="start")
    return gen_button, on_hold_override


@app.cell
def _(cfg, cps_cfg, gen_button, hub, mo, n_problems, on_hold_override, pool, run_dir):
    mo.stop(not on_hold_override.value, mo.md("*AdaTutor is on hold. Tick **Run anyway** only if the team lead asked for it.*"))
    mo.stop(not gen_button.value, mo.md("*Click to generate.*"))
    from tutor_rl.cps import run_cps
    from tutor_rl.episode import generate_many, pre_dialog_prompt
    from tutor_rl.nb import append_jsonl, read_jsonl
    from tutor_rl.openai_chat import OpenAIChatModel, model_from_section
    from tutor_rl.rewards import solve_rate
    from tutor_rl.vllm_server import (
        ensure_vllm_env,
        export_env,
        gpu_report,
        kill_stale_vllm,
        start_server,
    )

    _vllm = ensure_vllm_env(run_dir.parent.parent / "vllm-env")
    kill_stale_vllm()
    _t = {**cfg.tutor, "vllm_args": ["--enable-prefix-caching", "--default-chat-template-kwargs", '{"enable_thinking": false}',
                                     "--limit-mm-per-prompt", '{"image": 0, "video": 0}']}  # fmt: skip
    with mo.status.spinner(title="Starting the base tutor and the student…"):
        _servers = [start_server(_vllm, "student", cfg.student, run_dir / "logs"), start_server(_vllm, "tutor", _t, run_dir / "logs")]
    export_env(_servers[0], cfg.student["env_prefix"])
    mo.output.append(mo.md(gpu_report()))
    _tutor = OpenAIChatModel(_servers[1].base_url, "tutor", temperature=cfg.tutor["temperature"], max_tokens=cfg.tutor["max_tokens_per_turn"], max_workers=128)
    _student = model_from_section(cfg.student)
    _student.max_workers = 128
    _final = model_from_section(cfg.student, max_tokens_key="max_tokens_final")
    _final.max_workers = 128

    _out = run_dir / "gen" / "cps.jsonl"
    _stats_path = run_dir / "gen" / "rounds.jsonl"
    _done = {r["problem_id"] for r in read_jsonl(run_dir / "gen" / "problems_done.jsonl")}
    _cands = [p for p in pool if p.id not in _done]
    random.Random(cfg.seed).shuffle(_cands)
    _need = n_problems - len(_done)
    for _i in range(0, max(0, _need), 100):
        _batch = _cands[_i * 3 : _i * 3 + 300]  # over-sample: some are solved alone
        _pre = generate_many(_final, [pre_dialog_prompt(p) for p in _batch], n=4)
        _hard = [p for p, a in zip(_batch, _pre) if solve_rate(a, p.answer) < 0.5][: min(100, _need - _i)]

        def _log(depth, stats):
            append_jsonl(_stats_path, [{"depth": depth, **stats}])
            mo.output.replace(mo.md(f"depth {depth}: {stats}"))

        _ex = run_cps(_hard, _tutor, _student, _final, cps_cfg, on_round=_log)
        append_jsonl(_out, [e.to_dict() for e in _ex])
        append_jsonl(run_dir / "gen" / "problems_done.jsonl", [{"problem_id": p.id} for p in _hard])
        if hub is not None:
            hub.upload_run(run_dir, include=["gen/**", "data/**"], message=f"CPS {len(read_jsonl(_out))} examples")
    for _s in _servers:
        _s.stop()
    if hub is not None:
        hub.wait()
    mo.md(f"{len(read_jsonl(_out))} CPS examples; servers stopped.")
    return


@app.cell
def _(gen_button, mo, run_dir):
    gen_button.value
    from tutor_rl.nb import read_jsonl as _read

    cps_rows = _read(run_dir / "gen" / "cps.jsonl")
    _rounds = _read(run_dir / "gen" / "rounds.jsonl")
    mo.stop(not cps_rows, mo.md("_No CPS examples yet._"))
    import matplotlib.pyplot as plt

    from tutor_rl.cps import STRATEGIES

    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(11, 3))
    _wins = {s: sum(r["strategy"] == s for r in cps_rows) for s in STRATEGIES}
    _a.bar(list(_wins), list(_wins.values()), color="#2a78d6")
    _a.set_title("Best strategy per kept context", loc="left", fontsize=10)
    _a.tick_params(axis="x", rotation=25)
    _depths = sorted({r["depth"] for r in _rounds})
    for _key, _col in (("kept", "#2a78d6"), ("ties", "#8a8a8a"), ("all_zero", "#eb6834")):
        _b.plot(_depths, [sum(r[_key] for r in _rounds if r["depth"] == d) / max(1, sum(r["contexts"] for r in _rounds if r["depth"] == d)) for d in _depths], marker="o", label=_key, color=_col)
    _b.set_title("Share of contexts by outcome, per tutor turn", loc="left", fontsize=10)
    _b.legend(frameon=False)
    for _ax in (_a, _b):
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"**{len(cps_rows)}** examples · leaked candidates disqualified: {sum(r.get('leaked_candidates', 0) for r in _rounds)}"),
        _fig,
        mo.accordion({f"{r['problem_id']} · depth {r['depth']} · {r['strategy']}": mo.md(
            "\n\n".join(f"**{m['role']}:** {m['content'][:600]}" for m in r["messages"][1:]) + f"\n\n**target:** {r['target']}\n\nscores {r['scores']}"
        ) for r in cps_rows[:6]}),
    ])
    return (cps_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B. LoRA SFT on the strategy-tagged replies
    """)
    return


@app.cell
def _(mo):
    sft_button = mo.ui.run_button(label="Train")
    sft_button
    return (sft_button,)


@app.cell
def _(cfg, cps_rows, hub, mo, run_dir, sft_button, sft_cfg):
    mo.stop(not sft_button.value, mo.md("*Click **Train**.*"))
    import torch

    from tutor_rl.cps import cps_samples
    from tutor_rl.nb import plot_curves
    from tutor_rl.policy import load_tutor
    from tutor_rl.sft import train_sft

    torch.cuda.set_per_process_memory_fraction(float(cfg.gpu.get("max_fraction", 0.8)), 0)
    with mo.status.spinner(title="Loading Qwen3.5-9B + new LoRA…"):
        policy = load_tutor(cfg.tutor)
    _rows = list(cps_rows)
    random.Random(cfg.seed).shuffle(_rows)
    _n_eval = max(1, int(sft_cfg.get("eval_fraction", 0.05) * len(_rows)))
    _train, _eval = cps_samples(policy, _rows[_n_eval:]), cps_samples(policy, _rows[:_n_eval])
    _cfg = dict(sft_cfg)
    if "max_steps" in _cfg:
        _train = _train[: _cfg["max_steps"] * _cfg["samples_per_step"]]
        _cfg["epochs"] = 1
    _hist = []

    def _on_step(m):
        _hist.append(m)
        mo.output.replace(mo.vstack([
            mo.md(f"step {m['step']}/{m['steps']} · loss {m['loss']:.3f}"),
            plot_curves(_hist, [("loss", "train loss", 1), ("eval_loss", "eval loss", 1)], save=run_dir / "plots" / "training_curves.png"),
        ]))

    def _on_save(path):
        if hub is not None:
            hub.upload_checkpoint(run_dir, path)

    cps_adapter = train_sft(policy, _train, _cfg, run_dir, on_step=_on_step, on_save=_on_save, eval_samples=_eval)
    if hub is not None:
        hub.upload_run(run_dir, include=["metrics.jsonl", "final/**", "plots/**", "gen/**"], message="Final adapter").result()
        hub.wait()
    mo.output.replace(mo.vstack([
        mo.md(f"Done: `{cps_adapter}`. Strip `<strategy>…</strategy>` before showing replies (the eval notebook's benchmarks see the tag; HarnessStress's judge ignores it)."),
        plot_curves(_hist, [("loss", "train loss", 1), ("eval_loss", "eval loss", 1)], save=run_dir / "plots" / "training_curves.png"),
    ]))
    return


if __name__ == "__main__":
    app.run()
