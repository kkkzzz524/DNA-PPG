"""Plot matched ablations, with one measurement scale per outcome."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.ablate_5b import DEST, GROUPS

COLORS = ["#46739b", "#2f9897", "#c78739", "#846ca3", "#19395c"]
TASKS = ["SBP", "DBP", "HR"]
LABELS = ["收缩压 · mmHg", "舒张压 · mmHg", "心率 · bpm"]


def export(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def bars(ax, values, title, digits=2):
    rect = ax.bar(list(GROUPS), values, color=COLORS, width=0.69)
    ax.bar_label(rect, fmt=f"%.{digits}f", padding=4, fontsize=10)
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_title(title, pad=12)
    ax.grid(axis="y", alpha=0.13)
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "axes.unicode_minus": False,
            "text.color": "#173756",
            "axes.titlecolor": "#173756",
            "axes.edgecolor": "#b6c2cb",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    names = list(GROUPS)
    g = pd.read_csv(DEST / "geometry.csv", index_col=0).loc[names]
    s = (
        pd.read_csv(DEST / "summary.csv")
        .pivot(index="model", columns="target", values="mae")
        .loc[names]
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for i, t in enumerate(TASKS):
        bars(axes[0, i], s[t], LABELS[i] + "  (MAE ↓)")
    bars(axes[1, 0], g.mean_cos, "平均余弦相似度", 3)
    bars(axes[1, 1], g["rank"], "中心化有效秩")
    bars(axes[1, 2], 100 * g.pc1, "第一主成分方差占比 (%)")
    fig.suptitle("5B 组分消融    /    PPG-BP 折外预测与 VitalDB 留出特征", fontsize=16)
    export(fig, "overview")
    data = pd.read_csv(DEST / "contrasts.csv")
    labels = [
        "形态单支对随机   S1 − 随机",
        "生理单支对随机   S3 − 随机",
        "加入形态   S4 − S3",
        "时频加权   S2 − S1",
        "时频加权   Full − S4",
        "加入生理   S4 − S1",
        "加入生理   Full − S2",
        "形态与时频   Full − S3",
        "完整对形态   Full − S1",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), sharey=True, layout="constrained")
    for i, t in enumerate(TASKS):
        ax = axes[i]
        d = data[data.target == t]
        ax.axvline(0, ls="--", color="#8294a8", lw=1)
        for j, row in enumerate(d.itertuples()):
            color = (
                "#006e6a" if row.high < 0 else ("#af4b30" if row.low > 0 else "#526b84")
            )
            ax.plot([row.low, row.high], [j, j], color=color, lw=1.8)
            ax.scatter(row.delta, j, color=color, s=32)
        ax.set_title(LABELS[i])
        ax.set_xlabel("MAE 差值")
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="y", alpha=0.12)
    fig.suptitle("配对差值与 95% 区间    /    零线左侧表示前一组误差更低", fontsize=15)
    export(fig, "effects")
    df = pd.read_csv(DEST / "training.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, k, metric, title in [
        (axes[0], 0, "morph_monitor", "形态分支"),
        (axes[1], 2, "phys_monitor", "生理分支"),
    ]:
        for name, color in zip(names, COLORS, strict=True):
            if GROUPS[name][k]:
                v = df[df.model == name]
                ax.plot(v.epoch, v[metric], label=name, color=color, marker="o", ms=4)
        ax.set(title=title, xlabel="训练轮次", ylabel="损失")
        ax.legend(frameon=False)
    fig.suptitle(
        "各组启用的分支损失    /    TF-Soft 改变形态目标分布，曲线仅用于观察训练过程",
        fontsize=13,
    )
    export(fig, "curves")


if __name__ == "__main__":
    main()
