"""Generate the stage 5B report figures from recorded measurements."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.ppgbp import PAPER
from scripts.train_5b import BATCH, OUT

PALETTE = {"random": "#8596a7", "official": "#204670", "5A": "#b88036", "5B": "#008379"}
LABEL = {
    "random": "随机初始化",
    "official": "官方预训练",
    "5A": "自主 5A",
    "5B": "自主 5B",
}
UNITS = ["收缩压  ·  mmHg", "舒张压  ·  mmHg", "心率  ·  bpm"]


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=175, bbox_inches="tight")
    plt.close(fig)


def bars(ax, series, title, digits=2):
    cols = list(series.index)
    rect = ax.bar(
        range(len(cols)), series, color=[PALETTE[c] for c in cols], width=0.65
    )
    ax.set_xticks(range(len(cols)), [LABEL[c] for c in cols], fontsize=9)
    ax.bar_label(
        rect,
        fmt=f"%.{digits}f",
        padding=4,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        zorder=5,
    )
    ax.set_title(title, pad=14)
    ax.set_ylim(0, series.max() * 1.24)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "axes.unicode_minus": False,
            "text.color": "#183550",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#adbdc8",
            "axes.titlecolor": "#183550",
        }
    )
    g = pd.read_csv(OUT / "geometry.csv", index_col=0).loc[list(PALETTE)]
    s = pd.read_csv(OUT / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (name, _), title in zip(axes, PAPER.items(), UNITS, strict=True):
        d = s[s.target == name].set_index("model").loc[["random", "official", "5B"]]
        bars(ax, d.mae, title)
        ax.axhline(d.baseline.iloc[0], ls="--", color="#c8563e", lw=1.4)
    fig.suptitle(
        "PPG-BP   /   三轮嵌套验证平均 MAE（越低越好）      ·      虚线为训练集中位数基线",
        fontsize=15,
    )
    save(fig, "probe")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, (key, title) in zip(
        axes,
        [
            ("mean_cos", "平均余弦相似度"),
            ("rank", "中心化有效秩"),
            ("pc1", "第一主成分方差占比（%）"),
        ],
        strict=True,
    ):
        bars(
            ax,
            g[key] * (100 if key == "pc1" else 1),
            title,
            3 if key == "mean_cos" else 2,
        )
    fig.suptitle("VitalDB   /   同一批 2,048 段留出信号的 Dense 特征", fontsize=15)
    save(fig, "geometry")
    tf = json.loads((OUT / "tfc.json").read_text())
    dna = json.loads((OUT / "dna.json").read_text())
    test = json.loads((OUT / "validation.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    best = min(tf[1:], key=lambda r: r["val"])["epoch"]
    for ax, key, label in zip(
        axes[:2],
        ["val", "recall"],
        ["TF-C 验证损失", "时频检索 Top-1（%）"],
        strict=True,
    ):
        k = 1 if key == "val" else 100
        ax.plot(
            [r["epoch"] for r in tf],
            [r[key] * k for r in tf],
            "o-",
            color=PALETTE["official"],
            label="原始",
        )
        ax.scatter(
            best,
            test["loss" if key == "val" else key] * k,
            color="#bd4c25",
            s=46,
            label="校准后",
            zorder=5,
        )
        if key == "recall":
            ax.axhline(100 / BATCH, ls="--", lw=1, color="gray", label="随机")
        ax.set_title(label)
    parts = np.array([r["components"] for r in dna])
    for i, (key, label) in enumerate(
        [("official", "联合"), ("5B", "形态"), ("5A", "生理")]
    ):
        axes[2].plot(
            [r["epoch"] for r in dna],
            parts[:, i],
            "o-",
            color=PALETTE[key],
            label=label,
        )
    axes[2].set_title("DNA-PPG 训练损失")
    for ax in axes:
        ax.set_xlabel("训练轮次")
        ax.legend(frameon=False, fontsize=9)
    save(fig, "training")


if __name__ == "__main__":
    main()
