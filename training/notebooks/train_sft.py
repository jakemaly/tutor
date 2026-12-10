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
    CONFIG = "sft"


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SFT · harness cold start (the shared base)

    **Idea.** Teach the 9B tutor the behaviour we want *in the app's own system prompt* by imitating a stronger teacher, keeping only the teacher's best dialogues.

    | From | What we take |
    | --- | --- |
    | HeuristicEdu (arXiv 2607.22996) | SFT on curated Socratic trajectories before any RL (their SFT alone: concept-reaching 30% → 50%). Their warning that a keyword "directness" penalty backfires → leaks are judged by an LLM rubric, never by keyword overlap. |
    | PEARL (arXiv 2605.29582) | Cold-start SFT on dialogues between a strong teacher and a **controllable** simulated student (profile + per-turn intent), which beat a plain simulator in their ablation (T2 → T3). |
    | Educator review | Step **back** on "I don't get it", small steps and short turns, train **in the harness**, messy real-chat openers, adversarial students. |

    **Pipeline.** (A) The teacher (Qwen3-32B) solves each problem in small steps, then tutors a scripted student (Llama-3.1-8B: 7 personas, openers styled on real WildChat messages) with the app's prompt plus private notes. A judge (Qwen2.5-14B) scores each dialogue on the rubric; only dialogues that clear every bar are kept. (B) The servers stop and Qwen3.5-9B gets LoRA SFT on the kept tutor turns, seeing **only the app's prompt** (the notes are never in the training data).

    **Outputs on the Hub** (private repo `socratictutor/tutor-sft`): `final/adapter`, `checkpoints/`, `metrics.jsonl`, and `gen/dialogues.jsonl` with every generated dialogue, its rubric scores and why it was kept or dropped. Evaluate with `training/eval_molab.py`.

    Smoke mode runs everything on 24 problems and 10 SFT steps (~25 min after downloads). The full run is about 4 h of generation plus 1.5 h of SFT on the RTX PRO 6000.
    """)
    return


@app.cell
def _(mo):
    hf_token = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="Hugging Face token", full_width=True)
    repo_ref = mo.ui.text(value=DEFAULT_REF, label=f"{REPO} branch or commit", full_width=True)
    work_root = mo.ui.text(value=str(Path.home() / "tutor-exp"), label="Work directory", full_width=True)
    smoke = mo.ui.checkbox(True, label="Smoke run (24 problems, 10 SFT steps)")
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
    from tutor_rl.data import prepare_data, read_problems
    from tutor_rl.hub import HubSync

    if hf_token.value:
        os.environ["HF_TOKEN"] = hf_token.value
    cfg = load_config(training_dir / "configs" / f"{CONFIG}.toml")
    gen_cfg = dict(cfg.raw["gen"])
    sft_cfg = {**cfg.raw["sft"], "seed": cfg.seed}
    run_name = cfg.run_name + ("-smoke" if smoke.value else "")
    if smoke.value:
        gen_cfg.update(problems=24, wildchat_openers=200, batch=24)
        sft_cfg.update(max_steps=10, save_steps=5, eval_steps=5)
    run_dir = Path(work_root.value) / "outputs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _data = run_dir / "data"
    manifest = json.loads((_data / "manifest.json").read_text()) if (_data / "manifest.json").exists() else prepare_data(cfg, _data)
    problems = read_problems(_data / "train.jsonl")[: gen_cfg["problems"]]
    _token = os.environ.get("HF_TOKEN")
    hub = HubSync(f"{hub_org.value}/{run_name}", token=_token) if _token else None
    mo.md(
        f"Run `{run_name}` → `{run_dir}` · {len(problems)} problems (data `{manifest['data_version']}`)"
        + (f" · Hub [{hub.repo_id}]({hub.url})" if hub else " · **no token: nothing is uploaded**")
    )
    return cfg, gen_cfg, hub, manifest, problems, run_dir, run_name, sft_cfg


@app.cell
def _(gen_cfg, mo, run_dir):
    from tutor_rl.simulator import wildchat_openers

    _path = run_dir / "data" / "wildchat_openers.json"
    if _path.exists():
        openers = json.loads(_path.read_text(encoding="utf-8"))
    else:
        with mo.status.spinner(title="Collecting homework-style first messages from WildChat-1M…"):
            openers = wildchat_openers(gen_cfg["wildchat_openers"], token=os.environ.get("HF_TOKEN"))
        _path.write_text(json.dumps(openers, ensure_ascii=False, indent=0), encoding="utf-8")
    mo.md(f"{len(openers)} real openers as style examples, e.g.:\n\n" + "\n".join(f"> {o}" for o in openers[:4]))
    return (openers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A. Generate and filter dialogues

    Starts teacher (45%), student (15%) and judge (15%) servers, then works through the problems in batches. Every dialogue is saved with its rubric and keep/drop reason, so a restarted session continues where it stopped. Problems are the high school + university mix from `[data]` (Big-Math school sources + WebInstruct-verified maths, physics and chemistry); each simulated student is told its level.
    """)
    return


@app.cell
def _(mo):
    gen_button = mo.ui.run_button(label="Start servers and generate")
    gen_button
    return (gen_button,)


@app.cell
def _(cfg, gen_button, gen_cfg, hub, mo, openers, problems, run_dir):
    # Returns gen_count so the dialogue view below re-reads the file only after generation ends.
    # Without a click nothing runs, and a session that only trains uses the dialogues on disk.
    gen_count = 0
    if gen_button.value:
        from tutor_rl.episode import run_episodes
        from tutor_rl.nb import append_jsonl, read_jsonl
        from tutor_rl.openai_chat import OpenAIChatModel, model_from_section
        from tutor_rl.sft import (
            FilterConfig,
            filter_episodes,
            filter_summary,
            notes_for,
            rejected_plan_row,
            teacher_plan_attempts,
        )
        from tutor_rl.simulator import sample_scripts
        from tutor_rl.vllm_server import (
            ensure_vllm_env,
            export_env,
            gpu_report,
            start_server,
            start_student_and_judge,
        )

        _vllm = ensure_vllm_env(run_dir.parent.parent / "vllm-env")
        with mo.status.spinner(title="Starting student, judge and teacher (downloads on first run)…"):
            gen_servers = start_student_and_judge(cfg, _vllm, run_dir / "logs")
            _teacher_srv = start_server(_vllm, "teacher", cfg.raw["teacher"], run_dir / "logs")
            export_env(_teacher_srv, cfg.raw["teacher"]["env_prefix"])
            gen_servers.append(_teacher_srv)
        mo.output.append(mo.md(gpu_report()))
        _t = cfg.raw["teacher"]
        teacher = OpenAIChatModel.from_env(_t["env_prefix"], temperature=_t["temperature"], max_tokens=_t["max_tokens_per_turn"], max_workers=96)
        planner = OpenAIChatModel.from_env(_t["env_prefix"], temperature=0.2, max_tokens=_t["max_tokens_plan"], max_workers=96)
        student = model_from_section(cfg.student)
        student.max_workers = 96
        final_student = model_from_section(cfg.student, max_tokens_key="max_tokens_final")
        judge = model_from_section(cfg.judge)
        _f = cfg.raw["filter"]
        filt = FilterConfig(min_scores={k: v for k, v in _f.items() if k != "max_talk_ratio"}, max_talk_ratio=_f["max_talk_ratio"])

        _out = run_dir / "gen" / "dialogues.jsonl"
        _done = {r["problem"]["id"] for r in read_jsonl(_out)}
        _todo = [p for p in problems if p.id not in _done]
        _rng = random.Random(cfg.seed + len(_done))
        _b = gen_cfg["batch"]
        for _i in range(0, len(_todo), _b):
            _chunk = _todo[_i : _i + _b]
            _attempts = teacher_plan_attempts(planner, _chunk)
            _ok = [(p, a["plan"]) for p, a in zip(_chunk, _attempts) if a["ok"]]
            _skipped = [rejected_plan_row(p, a) for p, a in zip(_chunk, _attempts) if not a["ok"]]
            if _ok:
                _eps = run_episodes(
                    [p for p, _ in _ok], teacher, student, cfg.episode,
                    scripts=sample_scripts(len(_ok), _rng, mix=cfg.episode.personas, max_turns=cfg.episode.max_turns, wildchat_openers=openers),
                    private_notes=[notes_for(p, pl) for p, pl in _ok], final_student=final_student,
                )
                append_jsonl(_out, filter_episodes(_eps, judge, filt))
            append_jsonl(_out, _skipped)
            _rows = read_jsonl(_out)
            _s = filter_summary([r for r in _rows if r.get("turns")])
            mo.output.replace(mo.md(
                f"{len(_rows)}/{len(problems)} problems · kept **{_s['kept']}** dialogues ({100 * _s['keep_rate']:.0f}%) · "
                f"drops: {_s['drop_reasons']}"
            ))
            if hub is not None:
                hub.upload_run(run_dir, include=["gen/**", "data/**"], message=f"Dialogues {len(_rows)}")
        for _srv in gen_servers:
            _srv.stop()
        if hub is not None:
            hub.wait()
        gen_count = len(read_jsonl(run_dir / "gen" / "dialogues.jsonl"))
        _status = mo.md("Generation finished; servers stopped (the GPU is free for SFT).")
    else:
        _status = mo.md("*Click to generate (skip this in a session that only trains).*")
    _status
    return (gen_count,)


@app.cell
def _(gen_count, mo, run_dir):
    gen_count  # re-read once generation has finished
    from tutor_rl.nb import dialogue_md as _dmd
    from tutor_rl.nb import read_jsonl as _read
    from tutor_rl.sft import filter_summary as _summary

    gen_rows = [r for r in _read(run_dir / "gen" / "dialogues.jsonl") if r.get("turns")]
    mo.stop(not gen_rows, mo.md("_No dialogues yet._"))
    import matplotlib.pyplot as plt

    _s = _summary(gen_rows)
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(11, 3))
    _p = _s["keep_rate_by_persona"]
    _a.bar(list(_p), [100 * v for v in _p.values()], color="#2a78d6")
    _a.set_title("Dialogues kept, by simulated student (%)", loc="left", fontsize=10)
    _a.tick_params(axis="x", rotation=25)
    _d = _s["drop_reasons"]
    _b.barh(list(_d), list(_d.values()), color="#eb6834")
    _b.set_title("Why dialogues were dropped", loc="left", fontsize=10)
    for _ax in (_a, _b):
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    _kept = [r for r in gen_rows if r["kept"]]
    _drop = [r for r in gen_rows if not r["kept"]]
    mo.vstack([
        mo.md(f"**{_s['kept']} kept / {_s['dialogues']}** · mean rubric of kept dialogues: {json.dumps({k: round(v, 2) for k, v in _s['mean_rubric_kept'].items()})}"),
        _fig,
        mo.accordion({
            **{f"kept · {r['student_script']['persona']} · {r['problem']['id']}": mo.md(_dmd(r)) for r in _kept[:6]},
            **{f"dropped ({r['why']}) · {r['problem']['id']}": mo.md(_dmd(r)) for r in _drop[:4]},
        }),
    ])
    return (gen_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Audit against the current harness prompt

    The harness prompt lost the worked-example skill, "give the full solution on explicit request" and the tool skills (study documents, flashcards, web search). Dialogues generated before that change may still show the old behaviour. This flags kept dialogues where the tutor states the answer before the student does, dumps a numbered solution or a turn over 120 words, or mentions a removed skill. Training always renders the prompt from `harness_system_prompt.txt` in this checkout, so a retrain uses the new prompt with no other change.
    """)
    return


@app.cell
def _(mo):
    drop_flagged = mo.ui.checkbox(value=True, label="Drop flagged dialogues before training")
    drop_flagged
    return (drop_flagged,)


@app.cell
def _(drop_flagged, gen_rows, mo):
    from tutor_rl.nb import dialogue_md as _dmd
    from tutor_rl.sft_audit import audit

    _a = audit(gen_rows)
    train_rows = _a["clean"] if drop_flagged.value else [r for r in gen_rows if r["kept"]]
    _advice = {
        "filter": "Few enough to drop: train on the clean dialogues.",
        "regenerate": "Too many to drop without losing coverage: regenerate the dialogues with the new prompt.",
    }[_a["advice"]]
    mo.vstack([
        mo.md(
            f"**{_a['flagged']} of {_a['kept']} kept dialogues flagged ({100 * _a['share']:.0f}%)** · "
            f"answer stated {_a['by_flag']['answer']} · solution dump {_a['by_flag']['solution']} · removed skill {_a['by_flag']['skill']} · "
            f"{_a['unchecked_answers']} answers too short to check · **{_advice}**\n\n"
            f"Training on **{len(train_rows)}** dialogues."
        ),
        mo.accordion({
            f"{', '.join(f)} · {r['student_script']['persona'] if r.get('student_script') else 'plain'} · {r['problem']['id']}": mo.md(
                "\n\n".join(f"> **{k}:** {v}" for k, v in f.items()) + "\n\n---\n\n" + _dmd(r)
            )
            for r, f in _a["examples"][:12]
        }) if _a["examples"] else mo.md("_Nothing flagged._"),
    ])
    return (train_rows,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B. LoRA SFT

    Each kept tutor turn is one sample: the app's prompt and the dialogue so far → the teacher's reply. 5% of dialogues are held out for an eval loss. Stop the generation servers first (section A does it when it finishes).
    """)
    return


@app.cell
def _(mo):
    sft_button = mo.ui.run_button(label="Train")
    sft_button
    return (sft_button,)


@app.cell
def _(cfg, hub, mo, run_dir, sft_button, sft_cfg, train_rows):
    mo.stop(not sft_button.value, mo.md("*Click **Train**.*"))
    import torch

    from tutor_rl.nb import plot_curves
    from tutor_rl.policy import load_tutor
    from tutor_rl.sft import sft_samples, train_sft

    torch.cuda.set_per_process_memory_fraction(float(cfg.gpu.get("max_fraction", 0.8)), 0)
    with mo.status.spinner(title="Loading Qwen3.5-9B + new LoRA…"):
        policy = load_tutor(cfg.tutor)
    _kept = list(train_rows)
    random.Random(cfg.seed).shuffle(_kept)
    _n_eval = max(1, int(sft_cfg.get("eval_fraction", 0.05) * len(_kept)))
    _train, _eval = sft_samples(policy, _kept[_n_eval:]), sft_samples(policy, _kept[:_n_eval])
    _cfg = dict(sft_cfg)
    if "max_steps" in _cfg:  # smoke: a few steps only
        _train = _train[: _cfg["max_steps"] * _cfg["samples_per_step"]]
        _cfg["epochs"] = 1
    _hist = []

    def _on_step(m):
        _hist.append(m)
        mo.output.replace(mo.vstack([
            mo.md(f"step {m['step']}/{m['steps']} · loss {m['loss']:.3f} · lr {m['lr']:.2e} · {m['seconds']}s/step"),
            plot_curves(_hist, [("loss", "train loss", 1), ("eval_loss", "eval loss", 1), ("grad_norm", "grad norm", 1)]),
        ]))

    def _on_save(path):
        if hub is not None:
            hub.upload_checkpoint(run_dir, path)

    mo.output.replace(mo.md(f"{len(_train)} training turns from {len(_kept) - _n_eval} dialogues; {len(_eval)} eval turns."))
    sft_adapter = train_sft(policy, _train, _cfg, run_dir, on_step=_on_step, on_save=_on_save, eval_samples=_eval)
    if hub is not None:
        hub.upload_run(run_dir, include=["metrics.jsonl", "final/**"], message="Final adapter").result()
        hub.wait()
    mo.output.replace(mo.vstack([
        mo.md(f"Done: `{sft_adapter}`" + (f" · [{hub.repo_id}]({hub.url}) `final/adapter`" if hub else "")),
        plot_curves(_hist, [("loss", "train loss", 1), ("eval_loss", "eval loss", 1)]),
        mo.md("Next: add `sft = Qwen/Qwen3.5-9B + " + (hub.repo_id if hub else "<repo>") + ":final/adapter` to `training/eval_molab.py`."),
    ]))
    return


if __name__ == "__main__":
    app.run()
