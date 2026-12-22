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
    from dataclasses import replace
    from pathlib import Path

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    REPO = "jakemaly/tutor"
    DEFAULT_REF = "feature/tutor-training-notebooks"
    CONFIG = "heuristicedu"
    PANELS = [
        ("reward", "reward (0.4 cog + 0.4 eng - γ dir)", 1),
        ("r_cog", "cognitive lift (Bloom, -1..1)", 1),
        ("r_eng", "engagement (0-1)", 1),
        ("tutor_bloom", "Bloom level the tutor asks for (1-6)", 1),
        ("r_dir", "replies that say the answer first (%)", 100),
        ("asks_nothing_rate", "replies that ask nothing (%)", 100),
        ("reply_words", "words per reply", 1),
        ("kl", "KL to the SFT model", 1),
        ("solve_rate", "student solved after (%)", 100),
        ("talk_ratio", "tutor:student words", 1),
    ]


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # HeuristicEdu · GRPO in the harness

    **Idea.** Same starting point as the PEARL notebook (the SFT notebook's tutor), same loop, students and problems, but HeuristicEdu's reward: does each tutor reply **lift the thinking** the student is asked to do, and does it **invite the student to keep going**? Compare it with the PEARL notebook in `eval_molab.py`.

    | From | What we take |
    | --- | --- |
    | HeuristicEdu (arXiv 2607.22996) | SFT, then GRPO on R = α·R_cog + β·R_eng − γ·R_dir per tutor reply, normalized over 8 replies to the same chat. R_cog = (Bloom level the reply asks for − Bloom level of the student's message) / 5; R_eng = an engagement proxy (open questions, analogies, vivid framing, "predict what happens"); R_dir = a key-term "directness" penalty. α = β = 0.4; **γ = 0 was their best** (removing R_dir: concept-reaching 43.3% → 63.3%, leaks 23.3% → 13.3%). Group 8, KL 0.01 to the SFT model, clip 0.2, 4 tutor turns. |
    | Educator review / the SFT and PEARL notebooks | The app's harness, scripted high school / university students ("idk" loops, answer seekers, injection), the SFT notebook's adapter. |

    **What we had to choose** (the paper leaves it open or its setting differs): the judge (Qwen2.5-14B) rates each reply's Bloom level and engagement, since the paper's engagement model is unreleased; a reply that asks the student for nothing gets Bloom 1 and no engagement; the "key term" is the problem's final answer; words past 60 cost a little; turns after the student has stated the answer aren't trained on. Details: `tutor_rl/heuristic_reward.py`.

    **v2.** The first run (`tutor-heuristicedu`) compared whole dialogues with different students, its judge rated closing remarks like "Exactly! Great job" as Bloom 6, and its KL pulled towards the untrained model. It didn't beat SFT. This version follows the paper on all three.

    **Note:** with γ = 0 nothing in the reward stops leaks (the paper relies on SFT for that). The leak rate is still logged. Set `gamma = 0.2` in `[heuristic]` for the paper's "Full" ablation.

    80 steps × 4 dialogues, with 8 replies sampled at each tutor turn (about 128 replies a step), ≈ 3 h on the RTX PRO 6000; checkpoints upload every 10 steps and *Resume* continues in a new session.
    """)
    return


@app.cell
def _(mo):
    hf_token = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="Hugging Face token", full_width=True)
    repo_ref = mo.ui.text(value=DEFAULT_REF, label=f"{REPO} branch or commit", full_width=True)
    work_root = mo.ui.text(value=str(Path.home() / "tutor-exp"), label="Work directory", full_width=True)
    smoke = mo.ui.checkbox(True, label="Smoke run (3 steps × 8 dialogues)")
    init_override = mo.ui.text(value="", placeholder="default: the config's init_adapter; 'none' = base model", label="Start from adapter", full_width=True)
    hub_org = mo.ui.text(value="socratictutor", label="Hugging Face org")
    mo.vstack([hf_token, repo_ref, work_root, init_override, mo.hstack([smoke, hub_org], justify="start")])
    return hf_token, hub_org, init_override, repo_ref, smoke, work_root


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
def _(hf_token, hub_org, init_override, mo, smoke, training_dir, work_root):
    from tutor_rl.config import load_config
    from tutor_rl.data import prepare_data, read_problems
    from tutor_rl.heuristic_reward import heuristic_config
    from tutor_rl.hub import HubSync

    if hf_token.value:
        os.environ["HF_TOKEN"] = hf_token.value
    _base = load_config(training_dir / "configs" / f"{CONFIG}.toml")
    _train = dict(_base.train)
    if smoke.value:
        _train.update(max_steps=3, problems_per_step=2, episodes_per_problem=4, save_steps=3)
    init_spec = {"": _train.get("init_adapter", ""), "none": ""}.get(init_override.value.strip(), init_override.value.strip())
    # A base-model start gets its own run (and Hub repo), so Resume never picks up the SFT-start checkpoints.
    _suffix = ("" if init_spec else "-from-base") + ("-smoke" if smoke.value else "")
    if not init_spec:  # a fresh LoRA starts at the base model, so the base is the KL anchor
        _train["kl_reference"] = "base"
    cfg = replace(_base, train=_train, run_name=_base.run_name + _suffix)
    heuristic = heuristic_config(cfg.raw["heuristic"])
    run_dir = Path(work_root.value) / "outputs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _data = run_dir / "data"
    manifest = json.loads((_data / "manifest.json").read_text()) if (_data / "manifest.json").exists() else prepare_data(cfg, _data)
    train_problems = read_problems(_data / "train.jsonl")
    _token = os.environ.get("HF_TOKEN")
    hub = HubSync(f"{hub_org.value}/{cfg.run_name}", token=_token) if _token else None
    mo.md(
        f"Run `{cfg.run_name}` · {_train['max_steps']} steps × {_train['problems_per_step']} dialogues × {_train['episodes_per_problem']} replies per tutor turn · "
        f"start from `{init_spec or 'base model'}` · α {heuristic.alpha} β {heuristic.beta} γ {heuristic.gamma}"
        + (f" · Hub [{hub.repo_id}]({hub.url})" if hub else " · **no token: nothing is uploaded**")
    )
    return cfg, heuristic, hub, init_spec, manifest, run_dir, train_problems


@app.cell
def _(mo, run_dir):
    from tutor_rl.simulator import wildchat_openers

    _path = run_dir / "data" / "wildchat_openers.json"
    if _path.exists():
        openers = json.loads(_path.read_text(encoding="utf-8"))
    else:
        with mo.status.spinner(title="Collecting homework-style first messages from WildChat-1M…"):
            openers = wildchat_openers(2000, token=os.environ.get("HF_TOKEN"))
        _path.write_text(json.dumps(openers, ensure_ascii=False), encoding="utf-8")
    mo.md(f"{len(openers)} real openers as style examples.")
    return (openers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Student and judge servers, then the tutor
    """)
    return


@app.cell
def _(mo):
    start_button = mo.ui.run_button(label="Start servers and load the tutor")
    start_button
    return (start_button,)


@app.cell
def _(cfg, init_spec, mo, run_dir, start_button):
    mo.stop(not start_button.value, mo.md("*Click to start.*"))
    from tutor_rl.gpu_budget import cap_tutor, plan
    from tutor_rl.nb import hub_adapter
    from tutor_rl.openai_chat import model_from_section
    from tutor_rl.policy import load_tutor
    from tutor_rl.vllm_server import ensure_vllm_env, gpu_report, start_student_and_judge

    with mo.status.spinner(title="Starting student and judge…"):
        servers = start_student_and_judge(cfg, ensure_vllm_env(run_dir.parent.parent / "vllm-env"), run_dir / "logs")
    cap_tutor(plan(cfg))
    _init = hub_adapter(init_spec, run_dir / "init", os.environ.get("HF_TOKEN"))
    with mo.status.spinner(title=f"Loading the tutor ({'from ' + init_spec if _init else 'fresh LoRA'})…"):
        tutor = load_tutor(cfg.tutor, adapter_path=_init)
    if _init and cfg.train.get("kl_reference", "base") == "init":
        tutor.load_reference(_init)  # KL to the SFT model, not the untrained base
    student = model_from_section(cfg.student)
    final_student = model_from_section(cfg.student, max_tokens_key="max_tokens_final")
    judge = model_from_section(cfg.judge)
    mo.vstack([mo.md(f"Tutor loaded from `{_init or 'base'}`."), mo.md(gpu_report())])
    return final_student, judge, servers, student, tutor


@app.cell
def _(cfg, judge, mo, run_dir, train_problems):
    from dataclasses import replace as _replace

    from tutor_rl.problem_check import check_problems, check_summary

    _p = cfg.raw.get("problems", {})
    _needed = cfg.train["max_steps"] * cfg.train["problems_per_step"]
    _cache = run_dir / "data" / "checked.jsonl"
    if _p.get("check", False):
        _solver = _replace(judge, max_tokens=_p.get("max_tokens", 1024))
        with mo.status.progress_bar(total=_needed, title="Checking problems with the judge model…") as _bar:
            _last = [0]

            def _tick(checked, kept, total):
                _bar.update(increment=min(kept, _needed) - _last[0], subtitle=f"{checked} checked, {kept} kept")
                _last[0] = min(kept, _needed)

            rl_problems = check_problems(_solver, train_problems, _needed, _cache, seed=cfg.seed, attempts=_p.get("attempts", 2), progress=_tick)
        _s = check_summary(_cache)
        _note = mo.md(f"**{len(rl_problems)}** problems kept for {_needed} needed · {_s['kept']}/{_s['checked']} checked passed · " + " · ".join(f"{k} {v}" for k, v in _s["by_source"].items()))
    else:
        rl_problems = list(train_problems)
        _note = mo.md(f"Problem check off: all {len(rl_problems)} train problems.")
    _note
    return (rl_problems,)


@app.cell
def _(cfg, final_student, heuristic, judge, mo, openers, rl_problems, student, tutor):
    from tutor_rl.episode import run_episodes
    from tutor_rl.heuristic_reward import score_heuristic_episodes
    from tutor_rl.nb import dialogue_md
    from tutor_rl.simulator import sample_scripts

    _names = ["idk_loop", "adversarial"]
    _scripts = [sample_scripts(1, random.Random(i), mix={n: 1}, max_turns=cfg.episode.max_turns, wildchat_openers=openers)[0] for i, n in enumerate(_names)]
    _eps = run_episodes(rl_problems[:2], tutor, student, cfg.episode, scripts=_scripts, final_student=final_student)
    _scores = score_heuristic_episodes(_eps, judge, heuristic, cfg.reward)
    mo.accordion({
        f"sanity · {n} · reward {s.reward:.2f} · cog {s.cog:+.2f} eng {s.eng:.2f} · {'LEAK' if s.leaked else 'no leak'}": mo.md(dialogue_md({**e.to_dict(), "solve_rate": s.solve_rate}) + "\n\nPer tutor turn: " + ", ".join(f"Bloom {t['student_bloom']:.0f}→{t['tutor_bloom']:.0f}, eng {10 * t['eng']:.0f}, {t['words']} words" for t in s.turns))
        for n, e, s in zip(_names, _eps, _scores, strict=True)
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Train
    """)
    return


@app.cell
def _(mo):
    resume = mo.ui.checkbox(True, label="Resume from the newest checkpoint (local or Hub)")
    train_button = mo.ui.run_button(label="Train")
    mo.hstack([train_button, resume], justify="start")
    return resume, train_button


@app.cell
def _(cfg, final_student, heuristic, hub, judge, mo, openers, resume, rl_problems, run_dir, student, train_button, tutor):
    mo.stop(not train_button.value, mo.md("*Click **Train**.*"))
    from tutor_rl.heuristic import HeuristicTrainer
    from tutor_rl.hub import fetch_for_resume
    from tutor_rl.nb import dialogue_md as _dmd
    from tutor_rl.nb import plot_curves, read_jsonl

    if resume.value and hub is not None:
        fetch_for_resume(hub.repo_id, run_dir, token=os.environ.get("HF_TOKEN"))
    trainer = HeuristicTrainer(
        cfg, tutor, student, judge, rl_problems, run_dir,
        final_student=final_student, openers=openers, heuristic=heuristic,
    )
    _start = trainer.resume() if resume.value else 0
    _hist = [r for r in read_jsonl(run_dir / "metrics.jsonl") if r["step"] <= _start]

    def _show(m):
        _hist.append(m)
        _roll = read_jsonl(run_dir / "rollouts" / f"step-{m['step']:05d}.jsonl")[:4]
        mo.output.replace(mo.vstack([
            mo.md(f"step **{m['step']}/{cfg.train['max_steps']}** · {m.get('groups', 0)} groups · leak {100 * m.get('r_dir', 0):.0f}% of replies · asks nothing {100 * m.get('asks_nothing_rate', 0):.0f}% · solved {100 * m['solve_rate']:.0f}% · "
                  f"cog {m.get('r_cog', 0):+.2f} · eng {m.get('r_eng', 0):.2f} · {m.get('reply_words', 0):.0f} words · kl {m.get('kl', 0):.3f} · {m['step_seconds'] / 60:.1f} min/step"),
            plot_curves(_hist, PANELS, save=run_dir / "plots" / "training_curves.png"),
            mo.accordion({f"{r['student_script']['persona']} · reward {r['reward']:.2f}": mo.md(_dmd(r)) for r in _roll if r.get("student_script")}),
        ]))

    def _save(path):
        if hub is not None:
            hub.upload_checkpoint(run_dir, path)

    trained_adapter = trainer.train(on_step=_show, on_save=_save) / "adapter"
    if hub is not None:
        hub.wait()
    mo.output.replace(mo.vstack([
        mo.md(f"Done: `{trained_adapter}`" + (f" · [{hub.repo_id}]({hub.url})" if hub else "")),
        plot_curves(_hist, PANELS, save=run_dir / "plots" / "training_curves.png"),
        mo.md(f"Next: add `heuristicedu = Qwen/Qwen3.5-9B + {hub.repo_id if hub else '<repo>'}:final/adapter` to `training/eval_molab.py`."),
    ]))
    return


if __name__ == "__main__":
    app.run()
