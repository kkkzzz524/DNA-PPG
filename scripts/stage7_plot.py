"""Task-specific performance matrix and paired effect plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from scripts.stage7 import ROOT
from scripts.stage7_stats import PAIRS

TASKS = [
    ("ppgbp", "SBP"),
    ("ppgbp", "DBP"),
    ("ppgbp", "HR"),
    ("dalia", "HR"),
    ("wesad", "valence"),
    ("wesad", "arousal"),
    ("ecsmp", "TMD"),
]
LABELS = [
    "PPG-BP\nSBP",
    "PPG-BP\nDBP",
    "PPG-BP\nHR",
    "DaLiA\nHR",
    "WESAD\nValence",
    "WESAD\nArousal",
    "ECSMP\nTMD",
]
ORDER = (
    ["S1", "S2", "S3", "S4", "Full"]
    + [p + "-" + m for p in "ABC" for m in ["S3", "S4", "Full"]]
    + ["random", "official", "5C"]
)


def save(fig, key):
    for ext in ("png", "svg"):
        fig.savefig(
            ROOT / f"{key}.{ext}", dpi=180, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def matrix(df):
    table = df.pivot(index="model", columns=["dataset", "task"], values="mean").loc[
        ORDER, TASKS
    ]
    rank = table.copy()
    for j in range(7):
        rank.iloc[:, j] = table.iloc[:, j].rank(ascending=j < 4)
    fig, ax = plt.subplots(figsize=(10.8, 9.2))
    ax.imshow(
        rank,
        cmap=LinearSegmentedColormap.from_list("r", ["#9edccd", "#f6f9fb", "#f5c9b8"]),
        aspect="auto",
    )
    for i, j in np.ndindex(table.shape):
        value = table.iloc[i, j]
        ax.text(
            j,
            i,
            f"{value:.2f}" if j < 4 else f"{value:.3f}",
            ha="center",
            va="center",
            color="#13384b",
            weight="bold" if rank.iloc[i, j] == 1 else "normal",
        )
    for y in [4.5, 7.5, 10.5, 13.5]:
        ax.axhline(y, color="white", lw=3)
    ax.axvline(3.5, color="white", lw=4)
    ax.set_xticks(range(7), LABELS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_title(
        "Mean out-of-fold performance   /   three grouped splits",
        loc="left",
        fontsize=16,
        pad=18,
    )
    ax.set_xlabel(
        "MAE: lower is better (mmHg, mmHg, bpm, bpm)       |       AUROC: higher is better\nTeal = better rank within a task. Last three rows are external controls.",
        labelpad=12,
    )
    save(fig, "performance")


def forest(effects):
    fig, axes = plt.subplots(1, 7, figsize=(15, 8), sharey=True)
    fig.subplots_adjust(wspace=0.12, left=0.14, top=0.84, bottom=0.16)
    for j, (ax, (dataset, task)) in enumerate(zip(axes, TASKS, strict=True)):
        sub = (
            effects[(effects.dataset == dataset) & (effects.task == task)]
            .set_index(["new", "base"])
            .loc[PAIRS]
        )
        limit = max(sub.sim_high.max(), -sub.sim_low.min()) * 1.05
        ax.set_xlim(-limit, limit)
        ax.set_ylim(len(PAIRS) - 0.5, -0.5)
        ax.axvline(0, color="#6a7d88", lw=1, ls="--")
        for i, r in enumerate(sub.itertuples()):
            color = "#007566" if r.gain > 0 else "#bc4e2a"
            ax.plot([r.sim_low, r.sim_high], [i, i], lw=1, color="#91a5b0")
            ax.plot([r.low, r.high], [i, i], lw=3, color=color, alpha=0.58)
            ax.scatter(
                r.gain,
                i,
                s=29,
                facecolors=color if r.sim_low * r.sim_high > 0 else "white",
                edgecolors=color,
                zorder=3,
            )
        for y in (5.5, 8.5, 11.5):
            ax.axhline(y, color="#c7d6db")
        ax.set_title(LABELS[j])
        ax.set_xlabel(["mmHg", "mmHg", "bpm", "bpm", "AUROC", "AUROC", "AUROC"][j])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.locator_params(axis="x", nbins=3)
    axes[0].set_yticks(range(len(PAIRS)), [f"{a} vs {b}" for a, b in PAIRS])
    fig.suptitle("Paired gains   /   right of zero favors the first model", fontsize=17)
    fig.legend(
        handles=[
            Line2D(
                [0], [0], color="#91a5b0", label="Task-wise simultaneous 95% interval"
            ),
            Line2D([0], [0], color="#007566", lw=3, label="Pointwise 95% interval"),
            Line2D(
                [0],
                [0],
                color="#333333",
                marker="o",
                ls="",
                label="Filled: simultaneous interval excludes zero",
            ),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    save(fig, "effects")


if __name__ == "__main__":
    matrix(pd.read_csv(ROOT / "summary.csv"))
    forest(pd.read_csv(ROOT / "effects.csv"))
