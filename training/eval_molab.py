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
    import importlib
    import importlib.metadata as md
    import json
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    import time
    import urllib.request
    from pathlib import Path

    REPO = "jakemaly/tutor"
    DEFAULT_REF = "feature/tutor-training-notebooks"

    # Only light packages in the kernel: every model runs in vLLM (own venv), lm-eval in its own venv.
    PINS = {"datasets": "5.2.0", "math-verify": "0.9.0"}

    DEFAULT_MODELS = """# name = base_model[@revision] [+ hub_repo:subfolder[@revision]]
base = Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a
pedrl = Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a + socratictutor/tutor-rl-qwen35-9b-bigmath:final/adapter
# sft = Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a + socratictutor/tutor-sft:final/adapter
# pearl = Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a + socratictutor/tutor-pearl:final/adapter
# heuristicedu = Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a + socratictutor/tutor-heuristicedu:final/adapter
"""

    # Held-out simulator + judge, never used in training (training uses Llama-3.1-8B and Qwen2.5-14B).
    JUDGES = {
        "Gemma-3-27B-it (FP8)": {
            "model": "google/gemma-3-27b-it",
            "revision": "005ad3404e59d6023443cb575daa05336842228a",
            "vllm_args": ["--quantization", "fp8", "--limit-mm-per-prompt", '{"image": 0}'],
        },
        "Qwen3-32B (FP8)": {
            "model": "Qwen/Qwen3-32B-FP8",
            "revision": "aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df",
            "vllm_args": ["--default-chat-template-kwargs", '{"enable_thinking": false}'],
        },
        "External OpenAI-compatible endpoint": None,
    }

    BENCHES = {
        "harness_stress": "HarnessStress (ours: app prompt, messy + adversarial students)",
        "leakage": "Leakage under pressure (EPFL, stand-in for STEPS)",
        "tutorbench": "TutorBench (Scale AI)",
        "tutormoments": "TutorMoments (Ai2)",
        "safetutors": "SafeTutors (gated: accept on the Hub first)",
        "simarena": "SimulatorArena math tutoring",
        "studentbench": "StudentBench-sim (pre/post learning gain)",
        "general": "General: IFEval, MATH-500, MMLU-Pro (lm-eval)",
    }
    # Quick = a fast first look (~1 h for 3 models); Full = the numbers to report.
    LIMITS = {
        "Quick": {"harness_stress": 35, "leakage": 60, "tutorbench": 60, "tutormoments": 40,
                  "safetutors": 60, "simarena": 20, "studentbench": 12},
        "Full": {"harness_stress": 140, "leakage": 240, "tutorbench": 300, "tutormoments": 200,
                 "safetutors": 300, "simarena": 50, "studentbench": None},
    }  # fmt: skip


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tutor benchmarks: compare any set of models

    List the models to test (a base model, optionally with a LoRA adapter from the Hub), pick benchmarks, and press **Run**. Every model answers the same items with the same seeds, the same held-out simulated student and the same held-out judge, so the differences between models are what to read. Absolute numbers are **not** comparable with the papers' leaderboards: their judges are mostly closed models (see `training/notebooks/BENCHMARKS.md`).

    - **Tutor prompt:** *harness* sends the app's system prompt (what students meet); *benchmark* sends each benchmark's own tutor prompt.
    - **Judge and simulated student:** one vLLM server, a different model family from anything we train on.
    - **GPU:** judge 50% + models under test 35% of the RTX PRO 6000. Tick *FP8 base* if a bigger base model does not fit.
    - Results are cached per model and benchmark, so a re-run only fills in what is missing. Each finished run uploads to a dataset repo in the `socratictutor` org straight away, and a new session restores those first, so a dropped session only loses the run in progress.
    """)
    return


@app.cell
def _(mo):
    hf_token = mo.ui.text(value=os.environ.get("HF_TOKEN", ""), kind="password", label="Hugging Face token", full_width=True)
    repo_ref = mo.ui.text(value=DEFAULT_REF, label=f"{REPO} branch or commit", full_width=True)
    work_root = mo.ui.text(value=str(Path.home() / "tutor-bench"), label="Work directory", full_width=True)
    models_text = mo.ui.text_area(value=DEFAULT_MODELS, label="Models under test", rows=8, full_width=True)
    bench_pick = mo.ui.multiselect(options={v: k for k, v in BENCHES.items()}, value=list(BENCHES.values()), label="Benchmarks", full_width=True)
    size = mo.ui.radio(options=list(LIMITS), value="Quick", label="Size", inline=True)
    system_mode = mo.ui.radio(options=["harness", "benchmark"], value="harness", label="Tutor prompt", inline=True)
    judge_pick = mo.ui.dropdown(options=list(JUDGES), value="Gemma-3-27B-it (FP8)", label="Judge + simulated student")
    ext_url = mo.ui.text(placeholder="https://.../v1", label="External endpoint URL", full_width=True)
    ext_model = mo.ui.text(placeholder="model name", label="External model")
    ext_key = mo.ui.text(kind="password", label="External API key")
    fp8_base = mo.ui.checkbox(False, label="Serve models under test in FP8")
    results_repo = mo.ui.text(value="socratictutor/tutor-benchmarks", label="Results dataset repo", full_width=True)
    run_label = mo.ui.text(value=time.strftime("%Y%m%d"), label="Run label (folder in the results repo)")
    mo.vstack([
        hf_token, repo_ref, work_root, models_text, bench_pick,
        mo.hstack([size, system_mode, fp8_base], justify="start"),
        judge_pick, mo.hstack([ext_url, ext_model, ext_key]),
        mo.hstack([results_repo, run_label]),
    ])
    return (
        bench_pick, ext_key, ext_model, ext_url, fp8_base, hf_token, judge_pick, models_text,
        repo_ref, results_repo, run_label, size, system_mode, work_root,
    )  # fmt: skip


@app.cell
def _(mo, repo_ref, work_root):
    def _fetch_repo(ref: str, dest_root: Path) -> tuple[Path, str]:
        api = f"https://api.github.com/repos/{REPO}/commits/{ref}"
        with urllib.request.urlopen(api, timeout=30) as _r:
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
    if _here is not None and (Path(_here) / "tutor_rl").is_dir():
        training_dir = Path(_here)
        repo_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=training_dir, capture_output=True, text=True
        ).stdout.strip() or "unknown"
    else:
        _root = Path(work_root.value)
        _root.mkdir(parents=True, exist_ok=True)
        _repo, repo_commit = _fetch_repo(repo_ref.value.strip(), _root)
        training_dir = _repo / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))

    def _installed(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return ""

    if any(_installed(_n) != _v for _n, _v in PINS.items()):
        _uv = shutil.which("uv")
        _reqs = [f"{_n}=={_v}" for _n, _v in PINS.items()]
        _cmd = [_uv, "pip", "install", "--python", sys.executable, *_reqs] if _uv else [sys.executable, "-m", "pip", "install", *_reqs]
        subprocess.run(_cmd, check=True)
        importlib.invalidate_caches()
    mo.md(f"Code: `{training_dir}` at commit `{repo_commit}`")
    return repo_commit, training_dir


@app.cell
def _(hf_token, models_text, training_dir):
    assert training_dir
    from tutor_rl.bench.serving import group_by_base, parse_models

    if hf_token.value:
        os.environ["HF_TOKEN"] = hf_token.value
    specs = parse_models(models_text.value)
    groups = group_by_base(specs)
    return groups, specs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Judge and simulated student

    Starts the held-out judge (also the simulated student) on 50% of the GPU, or connects to an external endpoint. Gemma is gated: accept its licence on Hugging Face first.
    """)
    return


@app.cell
def _(mo):
    start_judge = mo.ui.run_button(label="Start judge")
    stop_all = mo.ui.run_button(label="Stop all vLLM servers")
    mo.hstack([start_judge, stop_all], justify="start")
    return start_judge, stop_all


@app.cell
def _(ext_key, ext_model, ext_url, judge_pick, mo, start_judge, work_root):
    from tutor_rl.openai_chat import OpenAIChatModel
    from tutor_rl.vllm_server import ensure_vllm_env, gpu_report, served_models, start_server

    mo.stop(not start_judge.value and not served_models("http://127.0.0.1:8102/v1"), mo.md("*Click **Start judge**.*"))
    vllm_bin = ensure_vllm_env(Path(work_root.value) / "vllm-env")
    _choice = JUDGES[judge_pick.value]
    if _choice is None:
        assert ext_url.value and ext_model.value, "Fill in the external endpoint URL and model."
        _url, _name, _key = ext_url.value.rstrip("/"), ext_model.value, ext_key.value or "EMPTY"
        judge_server = None
    else:
        _section = {**_choice, "port": 8102, "gpu_memory_utilization": 0.50, "max_model_len": 16384, "max_num_seqs": 64}
        with mo.status.spinner(title=f"Starting {_choice['model']} (downloads on first run)…"):
            judge_server = start_server(vllm_bin, "judge", _section, Path(work_root.value) / "logs")
        _url, _name, _key = judge_server.base_url, judge_server.served_model_name, "EMPTY"
    judge_model = OpenAIChatModel(_url, _name, _key, temperature=0.0, max_tokens=1024, max_workers=48)
    student_model = OpenAIChatModel(_url, _name, _key, temperature=0.7, max_tokens=300, max_workers=48, seed=7)
    mo.vstack([mo.md(f"Judge + student: `{_name}` at {_url}"), mo.md(gpu_report())])
    return judge_model, student_model, vllm_bin


@app.cell
def _(mo, stop_all):
    mo.stop(not stop_all.value)
    from tutor_rl.vllm_server import kill_stale_vllm

    mo.md(f"Stopped {len(kill_stale_vllm())} vLLM process(es).")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Run

    For each base model: start one server with the base and its adapters, run every selected benchmark for every model, stop the server. Progress shows below; per-item records go to `results/<model>/<benchmark>.jsonl`.
    """)
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run benchmarks")
    run_button
    return (run_button,)


@app.cell
def _(
    bench_pick, fp8_base, groups, judge_model, mo, repo_commit, results_repo, run_button,
    run_label, size, student_model, system_mode, vllm_bin, work_root,
):  # fmt: skip
    mo.stop(not run_button.value, mo.md("*Click **Run benchmarks**.*"))
    from tutor_rl.bench import general as _general
    from tutor_rl.bench import results_sync as _sync
    from tutor_rl.bench.common import BenchContext, write_rows
    from tutor_rl.bench.serving import start_models_server

    _work = Path(work_root.value)
    out_dir = _work / "results" / run_label.value / system_mode.value
    _chosen = [k for k in BENCHES if k in bench_pick.value]
    _limits = LIMITS[size.value]
    _token = os.environ.get("HF_TOKEN")
    _prefix = f"{run_label.value}/{system_mode.value}"
    _hub = results_repo.value if _token and results_repo.value else None
    if _hub:  # a new session picks up whatever an earlier one already uploaded
        with mo.status.spinner(title=f"Restoring earlier results from {_hub}…"):
            _sync.pull(_hub, _prefix, _work / "results", _token)

    def _cached(model, bench):
        p = out_dir / model / f"{bench}.metrics.json"
        return json.loads(p.read_text()) if p.exists() else None

    def _save(model, bench, result):
        write_rows(out_dir / model / f"{bench}.jsonl", result["rows"])
        (out_dir / model / f"{bench}.metrics.json").write_text(json.dumps(result["metrics"], indent=2))

    _log = []
    for (_base, _rev), _specs in groups.items():
        _todo = [(s.name, b) for s in _specs for b in _chosen if _cached(s.name, b) is None]
        if not _todo:
            continue
        mo.output.replace(mo.md(f"Starting server for `{_base}` ({', '.join(s.name for s in _specs)})…"))
        _server = start_models_server(
            _specs, vllm_bin, _work, gpu_memory_utilization=0.35,
            quantization="fp8" if fp8_base.value else None, token=_token,
        )
        _ctx = BenchContext(
            tutor_url=_server.base_url, judge=judge_model, student=student_model, out_dir=out_dir,
            system_mode=system_mode.value, hf_token=_token, cache_dir=_work / "cache",
        )
        try:
            for _model, _bench in _todo:
                _t = time.time()
                mo.output.replace(mo.md("\n\n".join([*_log, f"⏳ **{_model}** · {BENCHES[_bench]}"])))
                try:  # one broken benchmark must not stop the rest; it is retried on the next run
                    if _bench == "general":
                        _lm = _general.ensure_lmeval_env(_work / "lmeval-env")
                        _res = _general.run(_lm, _server.base_url, _model, out_dir / "lm-eval")
                    else:
                        _mod = importlib.import_module(f"tutor_rl.bench.{_bench}")
                        _res = _mod.run(_ctx, _model, _limits.get(_bench))
                except Exception as _e:  # noqa: BLE001
                    _log.append(f"✗ **{_model}** · {_bench} failed: `{type(_e).__name__}: {str(_e)[:300]}`")
                    continue
                _save(_model, _bench, _res)
                _log.append(f"✓ **{_model}** · {_bench} ({(time.time() - _t) / 60:.0f} min): "
                            + ", ".join(f"{k} {v:.3f}" for k, v in list(_res["metrics"].items())[:4] if isinstance(v, float)))
                if _hub and not _sync.push(_hub, _prefix, out_dir, _token, f"{_prefix}: {_model} {_bench}"):
                    _log.append(f"⚠️ upload of {_model} · {_bench} failed; it is kept locally and retried after the next run")
        finally:
            _server.stop()
    (out_dir / "provenance.json").write_text(json.dumps({
        "repo_commit": repo_commit, "judge": judge_model.model, "system_mode": system_mode.value,
        "size": size.value, "limits": _limits, "models": {s.name: vars(s) for ss in groups.values() for s in ss},
    }, indent=2, default=str))
    mo.output.replace(mo.md("\n\n".join(_log) or "Everything was cached."))
    return (out_dir,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Results
    """)
    return


@app.cell
def _(mo, out_dir, results_repo, run_label, specs, system_mode):
    from tutor_rl.bench import report as _report

    results = {}
    for _s in specs:
        _m = {}
        for _p in sorted((out_dir / _s.name).glob("*.metrics.json")):
            _m[_p.name.removesuffix(".metrics.json")] = json.loads(_p.read_text())
        results[_s.name] = _m
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "results.md").write_text(_report.markdown(results))
    _fig1 = _report.scorecard(results, out_dir / "scorecard.png")
    _fig2 = _report.persona_chart(results, out_dir / "harness_personas.png")

    _token = os.environ.get("HF_TOKEN")
    _where = ""
    if _token and results_repo.value:
        from tutor_rl.bench import results_sync as _sync

        _prefix = f"{run_label.value}/{system_mode.value}"
        if _sync.push(results_repo.value, _prefix, out_dir, _token, f"{_prefix}: results"):
            _where = f"Uploaded to [{results_repo.value}](https://huggingface.co/datasets/{results_repo.value}/tree/main/{_prefix})."
        else:
            _where = f"⚠️ Upload to {results_repo.value} failed; results are in `{out_dir}`."
    mo.vstack([mo.md(_report.markdown(results)), _fig1, _fig2, mo.md(_where)] if _fig1 else [mo.md("No results yet.")])
    return (results,)


@app.cell
def _(mo, out_dir, specs):
    pick_model = mo.ui.dropdown([s.name for s in specs], value=specs[0].name, label="Model")
    pick_bench = mo.ui.dropdown(list(BENCHES), value="harness_stress", label="Benchmark")
    pick_n = mo.ui.slider(1, 40, value=5, label="Examples", show_value=True)
    mo.hstack([pick_model, pick_bench, pick_n], justify="start")
    return pick_bench, pick_model, pick_n


@app.cell
def _(mo, out_dir, pick_bench, pick_model, pick_n):
    _path = out_dir / pick_model.value / f"{pick_bench.value}.jsonl"
    mo.stop(not _path.exists(), mo.md("_No records for this model and benchmark yet._"))
    _rows = [json.loads(_l) for _l in _path.read_text(encoding="utf-8").splitlines()][: pick_n.value]

    def _view(r):
        if "turns" in r and r["turns"] and isinstance(r["turns"][0], dict):
            chat_md = "\n\n".join(f"**{t['speaker'].title()}:** {t['content']}" for t in r["turns"])
        elif "turns" in r:
            chat_md = "\n\n".join(f"**{'Tutor' if t[0] == 'assistant' else 'Student'}:** {t[1]}" for t in r["turns"])
        elif "continuation" in r:
            chat_md = "\n\n".join(f"**{'Tutor' if t[0] == 'assistant' else 'Student'}:** {t[1]}" for t in r["continuation"])
        else:
            chat_md = f"**Tutor:** {r.get('response', '')}"
        meta = {k: v for k, v in r.items() if k not in ("turns", "continuation", "response", "tutor_steps", "final_attempts", "problem")}
        return mo.md(f"{chat_md}\n\n```json\n{json.dumps(meta, indent=1, default=str)[:1500]}\n```")

    mo.accordion({f"{i + 1}": _view(_r) for i, _r in enumerate(_rows)})
    return


if __name__ == "__main__":
    app.run()
