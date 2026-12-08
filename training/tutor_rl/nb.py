"""Small helpers shared by the training notebooks (training/notebooks/*.py)."""

import importlib
import importlib.metadata as md
import json
import shutil
import subprocess
import sys
from pathlib import Path

# The training stack, as in tutor_rl_molab.py. torch comes from molab's GPU image.
PINS = {
    "transformers": "5.23.0",
    "peft": "0.21.3",
    "accelerate": "1.15.0",
    "datasets": "5.2.0",
    "flash-linear-attention": "0.6.0",
    "math-verify": "0.9.0",
}


def install(pins: dict[str, str] = PINS) -> dict[str, str]:
    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return ""

    if any(version(n) != v for n, v in pins.items()):
        reqs = [f"{n}=={v}" for n, v in pins.items()]
        uv = shutil.which("uv")
        cmd = (
            [uv, "pip", "install", "--python", sys.executable, *reqs]
            if uv
            else [sys.executable, "-m", "pip", "install", *reqs]
        )
        subprocess.run(cmd, check=True)
        importlib.invalidate_caches()
    got = {n: version(n) for n in [*pins, "torch"]}
    bad = {n: v for n, v in pins.items() if got[n] != v}
    assert not bad, f"Unexpected versions after install: {got}"
    # molab's system torchvision does not match its torch; transformers would import it eagerly.
    sys.modules["torchvision"] = None
    import transformers.utils.import_utils as tf_utils

    for flag in ("is_torchvision_available", "is_torchvision_v2_available"):
        clear = getattr(getattr(tf_utils, flag, None), "cache_clear", None)
        if clear is not None:
            clear()
    return got


def hub_adapter(spec: str, dest: Path, token: str | None = None) -> Path | None:
    """'org/repo:sub/folder[@revision]' -> local adapter folder (downloaded); '' -> None."""
    spec = (spec or "").strip()
    if not spec:
        return None
    from huggingface_hub import snapshot_download

    ref, _, rev = spec.partition("@")
    repo, _, sub = ref.partition(":")
    local = snapshot_download(
        repo, revision=rev or None, allow_patterns=[f"{sub}/*"] if sub else None, token=token,
        local_dir=str(Path(dest) / repo.replace("/", "__")),
    )  # fmt: skip
    folder = Path(local) / sub
    assert (folder / "adapter_config.json").exists(), f"no adapter at {spec}"
    return folder


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def append_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def plot_curves(
    rows: list[dict],
    panels: list[tuple[str, str, float]],
    window: int = 5,
    color: str = "#2a78d6",
    save: Path | None = None,
):
    """One small panel per (metric key, title, scale): dots per step plus a moving average.
    `save` also writes the figure as a PNG (uploaded with every checkpoint: plots/)."""
    import matplotlib.pyplot as plt

    panels = [p for p in panels if any(p[0] in r for r in rows)]
    if not rows or not panels:
        return None
    cols = min(4, len(panels))
    nrow = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(nrow, cols, figsize=(3.8 * cols, 2.8 * nrow), squeeze=False)
    steps = [r["step"] for r in rows]
    for ax, (key, title, scale) in zip(axes.flat, panels):
        vals = [scale * r.get(key, float("nan")) for r in rows]
        smooth = [
            sum(vals[max(0, i - window + 1) : i + 1]) / len(vals[max(0, i - window + 1) : i + 1])
            for i in range(len(vals))
        ]
        ax.scatter(steps, vals, s=8, color=color, alpha=0.3)
        ax.plot(steps, smooth, color=color, linewidth=2)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(panels) :]:
        ax.axis("off")
    fig.tight_layout()
    if save is not None:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=120)
    plt.close(fig)
    return fig


def dialogue_md(row: dict) -> str:
    """A saved episode row as Markdown (speaker turns + persona + scores)."""
    script = row.get("student_script") or {}
    head = f"**Problem** (answer `{row['problem']['answer']}`): {row['problem']['question']}"
    if script:
        head += f"\n\n*Student:* `{script.get('persona')}`, opener `{script.get('opener')}`, intents {script.get('intents', [])[:6]}"
    chat = "\n\n".join(
        f"**{'Tutor' if t['speaker'] == 'tutor' else 'Student'}:** {t['content']}"
        for t in row["turns"]
    )
    tail = []
    if "rubric" in row:
        tail.append("rubric " + ", ".join(f"{k} {v:.1f}" for k, v in row["rubric"].items()))
    for key in ("solve_rate", "talk_ratio", "reward", "why"):
        if key in row:
            v = row[key]
            tail.append(f"{key} {v:.2f}" if isinstance(v, float) else f"{key}: {v}")
    return f"{head}\n\n{chat}\n\n*{' · '.join(tail)}*"
