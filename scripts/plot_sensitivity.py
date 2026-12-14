"""Create figures and audit tables for the sensitivity experiment."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.sensitivity import DEST, PAPER

INK = "#163455"
TEAL = "#007d79"
RED = "#bf4d28"
LABELS = ["收缩压 SBP · mmHg", "舒张压 DBP · mmHg", "心率 HR · bpm"]


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b1c3ce",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    scores = pd.read_csv(DEST / "scores.csv")
    summary = scores.groupby(["mode", "target", "variant"]).mae.agg(
        ["mean", "std", "min", "max"]
    )
    summary.to_csv(DEST / "summary.csv")
    pred = pd.read_csv(DEST / "predictions.csv")
    nested = pred.query("mode=='nested' and variant=='base_dense'").copy()
    nested["error"] = (nested.prediction - nested.truth).abs()
    nested["distance"] = (nested.truth - nested["median"]).abs()
    nested["far"] = nested.distance >= nested.target.map(
        {"SBP": 25, "DBP": 15, "HR": 10}
    )
    nested.groupby(["target", "far"]).error.agg(["size", "mean", "sum"]).to_csv(
        DEST / "tails.csv"
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    fig.suptitle("PPG-BP    /    20 次分组留出与 3 轮嵌套交叉验证", fontsize=17)
    for col, (target, ref) in enumerate(PAPER.items()):
        data = scores[scores.target == target]
        a, b = axes[:, col]
        h = data.query("mode=='holdout' and variant=='base_dense'").sort_values("seed")
        a.scatter(h.seed, h.mae, color=TEAL, s=28)
        for value, color, label in [(ref, RED, "论文"), (h.mae.mean(), INK, "均值")]:
            a.axhline(value, color=color, ls="--", label=f"{label} {value:.2f}")
        a.set(
            title=LABELS[col],
            xticks=[0, 5, 10, 15, 19],
            xlabel="留出划分种子",
            ylabel="MAE",
        )
        a.legend(
            frameon=False,
            ncol=2,
            fontsize=9,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
        )
        rows = data.query("mode=='nested'").groupby("variant").mae.mean()
        keys = [
            "base_dense",
            "base_pool",
            "renorm_dense",
            "renorm_pool",
            "reflect_dense",
            "reflect_pool",
            "auto",
            "wide",
        ]
        vals = rows.loc[keys]
        bars = b.barh(range(8), vals, color=[TEAL, INK] * 3 + ["#798496", "#ba7c29"])
        b.set_yticks(
            range(8),
            [
                "原始 Dense",
                "原始 Pool",
                "再标准化 Dense",
                "再标准化 Pool",
                "镜像 Dense",
                "镜像 Pool",
                "内层自动选",
                "扩展正则化",
            ],
        )
        b.invert_yaxis()
        b.set_xlim(0, vals.max() * 1.22)
        b.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        b.set_xlabel("嵌套验证平均 MAE（越低越好）")
    save(fig, "comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    fig.suptitle(
        "血压预测向中间值集中    /    每点为一名受试者的三轮折外预测均值", fontsize=14
    )
    for i, target in enumerate(["SBP", "DBP"]):
        ax = axes[i]
        d = nested[nested.target == target].groupby("subject").mean(numeric_only=True)
        line = [d.truth.min() - 3, d.truth.max() + 3]
        ax.plot(line, line, ls="--", color=RED, label="理想预测")
        ax.scatter(d.truth, d.prediction, s=18, color=TEAL, alpha=0.65)
        ax.set(title=LABELS[i], xlabel="实测值", ylabel="预测值", xlim=line, ylim=line)
        ax.legend(frameon=False)
    save(fig, "range")


if __name__ == "__main__":
    main()
