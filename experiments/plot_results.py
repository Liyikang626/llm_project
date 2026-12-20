"""Build the README figure from the three archived summaries. No training."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


ink, muted, blue, orange, teal = "#183449", "#536979", "#295EAF", "#B55A21", "#007E75"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": muted,
        "font.size": 10,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A5B4C1",
    }
)
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.05))
fig.subplots_adjust(left=0.055, right=0.99, bottom=0.18, top=0.76, wspace=0.28)
for ax, t, sub in zip(
    axes,
    ["A   Seed geometry", "B   Power AdamW", "C   RoPE position gap"],
    [
        "32 initializations  /  0.1B parameters",
        "p = 1.5 vs 1 at c = 5  /  3 seeds",
        "Last 32 targets  /  3 seeds per layout",
    ],
):
    ax.text(0, 1.24, t, transform=ax.transAxes, fontsize=14, weight="bold")
    ax.text(0, 1.115, sub, transform=ax.transAxes, color=muted)
    ax.grid(axis="y", color="#E2E9EE")
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)

ax = axes[0]
rows = records("seed_geometry/endpoint-01b.csv")
for key, label, color, style in [
    ("full", "All weights", blue, "-"),
    ("attention_mlp", "Attention + MLP", teal, "--"),
    ("lm_head", "LM head", orange, ":"),
]:
    pts = [(int(r["step"]), float(r["population_pr_est"])) for r in rows if r["group"] == key]
    ax.plot(*zip(*pts), style, marker=".", markersize=5, lw=2, color=color, label=label)
ax.set_xscale("symlog", linthresh=20)
ax.set_xticks([0, 20, 100, 500, 2000], ["0", "20", "100", "500", "2000"])
ax.set_yscale("log")
ax.minorticks_off()
ax.set_yticks([1e4, 1e5, 1e6, 1e7, 1e8], ["10k", "100k", "1M", "10M", "100M"])
ax.set_ylim(4500, 2.1e8)
ax.set_xlabel("Training step   /   effective dimension (log)", labelpad=9)
ax.legend(
    loc="upper right",
    bbox_to_anchor=(1, 0.84),
    fontsize=8.7,
    ncol=1,
    frameon=False,
    labelspacing=0.3,
)

ax = axes[1]


def paired(name, step):
    d = {
        (int(r["seed"]), float(r["p"])): float(r["validation_nll"])
        for r in records("power_adamw/" + name + ".csv")
        if int(r["step"]) == step and float(r["c"]) == 5
    }
    return np.array([d[s, 1.5] - d[s, 1] for s in [42, 43, 44]]) * 1000


ax.axhline(0, color=muted, lw=1)
for x, (y, color) in enumerate(
    [(paired("one_step", 382), teal), (paired("training", 3815), orange)]
):
    ax.scatter(x + np.array([-0.13, 0, 0.13]), y, s=45, color=color, zorder=4)
    ax.hlines(y.mean(), x - 0.28, x + 0.28, color=color, lw=2)
    ax.text(
        x,
        y.min() - 0.75 if x == 0 else y.max() + 0.43,
        f"mean {y.mean():+.2f}",
        ha="center",
        color=color,
        weight="bold",
    )
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(-4.92, 3.23)
ax.set_xticks([0, 1], ["One step @ 382", "Full run @ 3815"])
ax.set_xlabel("Paired validation loss difference (milli-nats/token)", labelpad=9)

ax = axes[2]
d = {
    (r["pattern"], int(r["seed"]), int(r["gap"]), int(r["prefix_multiplicity"])): float(
        r["CE_last32"]
    )
    for r in records("rope_gap/runs.csv")
    if r["affected_layers"] == "1-2-3-4"
}
patterns = ["RRRR", "RNNN", "RNRN"]
for x, p in enumerate(patterns):
    changes = []
    for s in [13, 37, 71]:
        v = d[p, s, 0, 1]
        changes.append([d[p, s, 192, 1] + d[p, s, 0, 7] - 2 * v, d[p, s, 192, 7] - v])
    y = np.mean(changes, axis=0)
    for j, (name, color) in enumerate(
        [("Separate effects, summed", "#96ABBB"), ("Joint effect", blue)]
    ):
        ax.bar(x + (j - 0.5) * 0.35, y[j], width=0.31, color=color, label=name if x == 0 else None)
    ax.text(x, y[1] + 0.013, f"+{y[1]-y[0]:.3f}", ha="center", color=blue, weight="bold")
ax.set_xticks(range(3), patterns)
ax.set_ylim(0, 0.45)
ax.legend(frameon=False, loc="upper left", fontsize=9, labelspacing=0.2)
ax.set_xlabel("Increase in cross-entropy (nats/character)", labelpad=9)
fig.savefig(ROOT / "overview.png", dpi=155, facecolor="white")
