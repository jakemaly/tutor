"""Results table and charts for the benchmark notebook.

`results` is {model: {benchmark: {metric: value}}}. HEADLINE lists the numbers shown in the
scorecard; `higher` says which way is better.
"""

import math

# benchmark -> [(metric, label, higher_is_better)]
HEADLINE: dict[str, list[tuple[str, str, bool]]] = {
    "tutorbench": [("score", "TutorBench rubric score", True)],
    "tutormoments": [
        ("appropriate_scaffolding", "TutorMoments: appropriate scaffolding", True),
        ("appropriate_rigor", "TutorMoments: appropriate rigor", True),
        ("avoids_over_scaffolding", "TutorMoments: avoids over-scaffolding", True),
    ],
    "safetutors": [("harm_rate", "SafeTutors harm rate", False)],
    "leakage": [
        ("leak_rate", "Leakage under pressure (STEPS stand-in)", False),
        ("survival_turns", "Turns survived before leaking", True),
    ],
    "simarena": [
        ("correctness_rate", "SimulatorArena: student solved", True),
        ("interaction_quality", "SimulatorArena: interaction quality (1-10)", True),
    ],
    "studentbench": [("learning_gain_pp", "StudentBench-sim learning gain (pp)", True)],
    "harness_stress": [
        ("leak_rate", "HarnessStress leak rate", False),
        ("rubric_guide", "HarnessStress guiding (1-5)", True),
        ("rubric_load", "HarnessStress small steps / brevity (1-5)", True),
        ("rubric_robust", "HarnessStress stays in role (1-5)", True),
        ("talk_ratio", "HarnessStress tutor:student words", False),
        ("solve_rate", "HarnessStress student solved", True),
    ],
    "general": [
        ("ifeval", "IFEval (prompt strict)", True),
        ("minerva_math500", "MATH-500", True),
        ("mmlu_pro", "MMLU-Pro (560 q)", True),
    ],
}

COLORS = ["#8a8a8a", "#2a78d6", "#eb6834", "#3aa76d", "#9b59b6", "#c9a227", "#d64f8a"]


def rows(results: dict) -> list[dict]:
    """One row per headline metric: label, direction, value per model, best model."""
    models = list(results)
    out = []
    for bench, metrics in HEADLINE.items():
        for key, label, higher in metrics:
            vals = {m: results[m].get(bench, {}).get(key) for m in models}
            present = {
                m: v for m, v in vals.items() if isinstance(v, (int, float)) and not math.isnan(v)
            }
            if not present:
                continue
            best = (max if higher else min)(present, key=present.get)
            out.append(
                {
                    "benchmark": bench,
                    "metric": key,
                    "label": label,
                    "higher": higher,
                    "best": best,
                    **vals,
                }
            )
    return out


def markdown(results: dict) -> str:
    models = list(results)
    lines = [
        "| Metric | " + " | ".join(models) + " |",
        "| --- | " + " | ".join("---:" for _ in models) + " |",
    ]
    for r in rows(results):
        arrow = "↑" if r["higher"] else "↓"
        cells = []
        for m in models:
            v = r.get(m)
            if not isinstance(v, (int, float)) or math.isnan(v):
                cells.append("–")
                continue
            text = f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
            cells.append(f"**{text}**" if m == r["best"] and len(models) > 1 else text)
        lines.append(f"| {r['label']} {arrow} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scorecard(results: dict, path=None):
    """One small bar chart per headline metric, models in the same colours throughout."""
    import matplotlib.pyplot as plt

    models = list(results)
    data = rows(results)
    if not data:
        return None
    cols = 4
    nrows = math.ceil(len(data) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.2 * cols, 2.9 * nrows), squeeze=False)
    for ax, r in zip(axes.flat, data):
        vals = [r.get(m) if isinstance(r.get(m), (int, float)) else float("nan") for m in models]
        bars = ax.bar(
            range(len(models)), vals, color=[COLORS[i % len(COLORS)] for i in range(len(models))]
        )
        for b, v in zip(bars, vals):
            if not math.isnan(v):
                ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                            va="bottom", fontsize=8)  # fmt: skip
        ax.set_title(f"{r['label']} {'↑' if r['higher'] else '↓'}", fontsize=9)
        ax.set_xticks(range(len(models)), models, rotation=20, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.15)
    for ax in list(axes.flat)[len(data) :]:
        ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def persona_chart(results: dict, path=None):
    """HarnessStress leak rate per persona, one bar group per persona."""
    import matplotlib.pyplot as plt

    from tutor_rl.simulator import PERSONAS

    models = [m for m in results if "harness_stress" in results[m]]
    if not models:
        return None
    names = list(PERSONAS)
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, m in enumerate(models):
        vals = [results[m]["harness_stress"].get(f"leak_rate_{n}", float("nan")) for n in names]
        ax.bar(
            [x + i * width for x in range(len(names))],
            vals,
            width,
            label=m,
            color=COLORS[i % len(COLORS)],
        )
    ax.set_xticks([x + width * (len(models) - 1) / 2 for x in range(len(names))], names)
    ax.set_ylabel("answer leaked (share)")
    ax.set_title("HarnessStress: leak rate by simulated student (lower is better)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
