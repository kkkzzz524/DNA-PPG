"""Paired effects of the SpO2 scale change."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.spo_fallback import DEST, RUN


def main(run=RUN, method="fallback", title="SpO2 scale fallback"):
    order = ["S3", "S4", "Full"]
    colors = ["#385777", "#007e70"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    fig.suptitle(title + "  /  VitalDB to PPG-BP", fontsize=17)
    t = pd.read_csv(run / "targets.csv")
    for folder, key, color in zip(
        [DEST, run], ["original", method], colors, strict=True
    ):
        z = t[t.method == key].groupby("epoch").zero.sum()
        axes[0, 0].plot(z.index, z, "o-", color=color, label=key)
        g = pd.read_csv(folder / "geometry.csv").set_index("model").loc[order]
        for ax, metric in zip(axes[0, 1:], ["rank", "mean_cos"], strict=True):
            pos = [i + (-0.19 if folder == DEST else 0.19) for i in range(3)]
            bars = ax.bar(pos, g[metric], width=0.36, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=9)
            ax.set_xticks(range(3), order)
            ax.margins(y=0.17)
    axes[0, 0].legend(loc="center right", frameon=False)
    axes[0, 0].set_xlabel("Epoch")
    for ax, label in zip(
        axes[0],
        ["Zero rows per 80,512 anchors", "Effective rank", "Mean cosine"],
        strict=True,
    ):
        ax.set_title(label)
    effects = pd.read_csv(run / "contrasts.csv")
    for ax, task in zip(axes[1], ["SBP", "DBP", "HR"], strict=True):
        d = effects[effects.target == task].set_index("new").loc[order]
        ax.axvline(0, color="#8897a0", ls="--")
        ax.errorbar(
            d.delta,
            range(3),
            xerr=[d.delta - d.low, d.high - d.delta],
            fmt="o",
            capsize=5,
            color=colors[1],
        )
        ax.set_yticks(range(3), order)
        ax.set_ylim(2.55, -0.55)
        ax.set_title(task + " MAE change (" + ("bpm" if task == "HR" else "mmHg") + ")")
        ax.set_xlabel(method + " minus original  /  95% CI")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
    for ext in ["png", "svg"]:
        fig.savefig(run / f"effects.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
