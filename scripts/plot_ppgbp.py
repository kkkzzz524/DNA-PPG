"""Render the holdout results without refitting the estimators."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs/ppgbp"
INK = "#19324b"
TEAL = "#087e83"
RED = "#c35332"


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
    d = pd.read_csv(OUT / "predictions.csv")
    m = pd.read_csv(OUT / "metrics.csv")
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), layout="constrained")
    comp, panels = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    fig.suptitle(
        f"PPG-BP   /   测试集预测与误差分析      ·      {len(d)} 名受试者", fontsize=17
    )
    comp.suptitle("PPG-BP   /   平均绝对误差（MAE）     ·     越低越好", fontsize=15)
    for i, row in m.iterrows():
        name = row.target
        unit = "bpm" if name == "HR" else "mmHg"
        title = ["收缩压", "舒张压", "心率"][i] + f"   {name}  ({unit})"
        y = d[name]
        pred = d[name + "_pred"]
        err = pred - y
        a, b, c = axes[:, i]
        a.set_title(title, pad=10, weight="bold")
        bounds = [min(y.min(), pred.min()) - 3, max(y.max(), pred.max()) + 3]
        a.plot(bounds, bounds, "--", color=INK, lw=1)
        a.scatter(y, pred, color=TEAL, alpha=0.8, s=24)
        a.set(xlabel="实测值", ylabel="预测值", xlim=bounds, ylim=bounds)
        b.hist(err, bins=12, color=TEAL, edgecolor="white")
        b.axvline(0, color=INK, ls="--", lw=1)
        b.set(xlabel="预测值 − 实测值", ylabel="人数")
        c.scatter((y + pred) / 2, err, color=TEAL, s=22)
        for k in [-1.96, 0, 1.96]:
            h = row.ME + k * row.SD
            c.axhline(h, ls="--" if k else "-", color=RED if k else INK, lw=1)
            c.text(
                0.98,
                h,
                f"{h:.2f}",
                transform=c.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=9,
            )
        c.margins(y=0.16)
        c.set(
            xlabel="预测值与实测值的均值",
            ylabel="预测值 − 实测值",
            title="Bland–Altman",
        )
        p = panels[i]
        p.set_title(title)
        vals = [row.paper, row.MAE, row.median_baseline]
        bars = p.bar(
            ["论文", "本次", "中位数基线"],
            vals,
            color=[INK, TEAL, "#9cb1c1"],
            width=0.6,
        )
        p.bar_label(bars, fmt="%.2f", padding=4)
        p.set_ylim(0, max(vals) * 1.22)
    for f, stem in [(fig, "diagnostics"), (comp, "comparison")]:
        f.savefig(OUT / f"{stem}.png", dpi=200)
        f.savefig(OUT / f"{stem}.svg")
        plt.close(f)


if __name__ == "__main__":
    main()
