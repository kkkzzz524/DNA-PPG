"""Build an offline wrist adaptation report with paired diagnostics."""

import argparse
import base64
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

from scripts.transfer_report import GREY, INK, LABELS, RED, TEAL, chart, ci, plt, table
from scripts.transfer_split import TARGETS, digest, lock, require, verify

MODELS = {
    "direct": "直接迁移",
    "offset": "只校正偏置",
    "constant": "手环训练均值",
    "adapt": "手环 Ridge",
}
COLORS = [RED, GREY, INK, TEAL]


def direction(morph, audit, m):
    fig, axes = chart(2, 6.5)
    labels = ["AuroraBP", "手环训练组", "手环取反"]
    x = np.arange(3)
    ax = axes[0, 0]
    for key, dx, c, label in [
        ("positive_slope", -0.18, TEAL, "上升更陡"),
        ("positive_skew", 0.18, INK, "正偏度"),
    ]:
        bars = ax.bar(x + dx, morph[key] * 100, width=0.33, color=c, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, color=c)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 132)
    ax.legend(ncol=2, frameon=False, loc="upper center")
    ax.set_title("方向指标占比（%）", loc="left")
    ax = axes[0, 1]
    ax.hist(audit.delta, bins=np.arange(-300, 301, 20), color=TEAL, edgecolor="white")
    ax.axvline(0, color=INK, lw=1)
    ax.set_title("合格窗中心与 ABPM 记录的时间差", loc="left")
    ax.set(xlabel="秒，负值为记录前", ylabel="片段数")
    for j, t in enumerate(TARGETS):
        ax = axes[1, j]
        rows = [
            m.loc["validation", t, k, "direct"].macro_mae
            for k in ["direct", "flip", "extra", "both"]
        ]
        bars = ax.barh(range(4), rows, color=[RED, TEAL, GREY, INK], height=0.49)
        ax.set_yticks(range(4), ["原方向", "取反", "加带通", "取反 + 带通"])
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
        ax.set_xlim(0, max(rows) * 1.22)
        ax.set_title("验证组 · " + LABELS[j] + "  MAE（mmHg）", loc="left")
    return fig


def paired(test, m):
    fig, axes = chart(2, 6.9)
    for j, t in enumerate(TARGETS):
        ax = axes[0, j]
        for i, (k, c) in enumerate(zip(MODELS, COLORS, strict=True)):
            r = m.loc["test", t, k, "direct"]
            ax.plot([r.lo, r.hi], [i, i], color=c, lw=3)
            ax.scatter(r.macro_mae, i, color=c, s=55, edgecolor="white", zorder=3)
            ax.text(
                r.hi + 0.5, i, f"{r.macro_mae:.2f}", va="center", color=c, weight="bold"
            )
        ax.set_yticks(range(4), MODELS.values())
        ax.set(
            xlim=(0, 35 if j == 0 else 21),
            ylim=(3.6, -0.6),
            xlabel="按人等权 MAE 和 95% 区间（mmHg）",
        )
        ax.set_title(LABELS[j], loc="left")
        ax = axes[1, j]
        diff = (
            (abs(test["adapt_" + t] - test[t]) - abs(test["direct_" + t] - test[t]))
            .groupby(test.subject)
            .mean()
            .sort_values()
        )
        ax.bar(np.arange(len(diff)) + 1, diff, color=np.where(diff < 0, TEAL, RED))
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_title(
            f"个人误差变化  ·  {(diff < 0).sum()} / {len(diff)} 人下降", loc="left"
        )
        ax.set(xlabel="按差值排序，各图独立", ylabel="重训减直接迁移（mmHg）")
    return fig


def agreement(test):
    fig, axes = chart(2, 7.3)
    for j, t in enumerate(TARGETS):
        y = test[t]
        ax = axes[0, j]
        lo = min(y.min(), test["direct_" + t].min(), test["adapt_" + t].min()) - 5
        hi = max(y.max(), test["direct_" + t].max(), test["adapt_" + t].max()) + 5
        for k, c in [("direct", RED), ("adapt", TEAL)]:
            ax.scatter(
                y,
                test[k + "_" + t],
                s=13,
                alpha=0.54,
                color=c,
                label=MODELS[k],
                edgecolors="none",
            )
        ax.plot([lo, hi], [lo, hi], "--", c=INK, lw=1)
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="参考血压（mmHg）",
            ylabel="预测血压（mmHg）",
        )
        ax.legend(frameon=False)
        ax.set_title(LABELS[j], loc="left")
        ax = axes[1, j]
        p = test["adapt_" + t]
        e = p - y
        ax.scatter((y + p) / 2, e, s=15, alpha=0.65, color=TEAL, edgecolors="none")
        for k in [-1.96, 0, 1.96]:
            v = e.mean() + k * e.std()
            c = RED if k == 0 else GREY
            ax.axhline(v, color=c, lw=1, ls="-" if k == 0 else "--")
            ax.text(
                0.99,
                v,
                f"{v:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                color=c,
                backgroundcolor="white",
            )
        ax.margins(y=0.12)
        ax.set_title("手环 Ridge   ·   Bland–Altman", loc="left")
        ax.set(xlabel="参考值与预测值的均值（mmHg）", ylabel="预测减参考（mmHg）")
    return fig


def report_fields(m, test):
    comparisons = []
    details = []
    timed = []
    fields = {}
    for t in TARGETS:
        r = m.loc["test", t, "adapt", "direct"]
        b = m.loc["test", t, "direct", "direct"]
        fields[t] = f"{r.macro_mae:.2f}"
        fields[t + "drop"] = f"{b.macro_mae - r.macro_mae:.2f}"
        for k in ("direct", "offset", "constant"):
            a = m.loc["test", t, "adapt", k]
            comparisons.append(
                [
                    t.upper(),
                    MODELS[k],
                    ci(a.delta_mae, a.delta_lo, a.delta_hi),
                    int(a.better),
                ]
            )
        for key, label in MODELS.items():
            a = m.loc["test", t, key, "direct"]
            details.append(
                [
                    t.upper(),
                    label,
                    a.macro_mae,
                    a.mae,
                    a.me,
                    a.sd,
                    a.rmse,
                    "—" if pd.isna(a.r) else f"{a.r:.3f}",
                    a.subject_mean_mae,
                    a.centered_mae,
                ]
            )
        for key in ["near", "far"]:
            a = m.loc[key, t, "adapt", "direct"]
            timed.append(
                [
                    t.upper(),
                    "≤60 秒" if key == "near" else ">60 秒",
                    int(a.people),
                    int(a.n),
                    m.loc[key, t, "direct", "direct"].macro_mae,
                    a.macro_mae,
                ]
            )
        hi = test[test[t] >= (140 if t == "sbp" else 90)]
        text = []
        for k in ("direct", "adapt"):
            text.append(f"{(hi[k + '_' + t] - hi[t]).mean():+.2f}")
        fields[t + "band"] = (
            f"{hi.subject.nunique()} 人、{len(hi)} 条，平均偏差由 {text[0]} 变为 {text[1]}"
        )
        fields[t + "sd"] = f"{r.reference_within_sd:.2f} / {r.pred_within_sd:.2f}"
        fields[t + "me"] = f"{b.me:+.2f} → {r.me:+.2f}"
        fields[t + "flip"] = (
            f"{m.loc['validation', t, 'direct', 'direct'].macro_mae:.2f} → {m.loc['validation', t, 'flip', 'direct'].macro_mae:.2f}"
        )
    fields["comparisons"] = table(
        "指标|比较对象|重训减对照 [95% CI]|重训误差较低的人数", comparisons
    )
    fields["details"] = table(
        "指标|方法|等权 MAE|逐条 MAE|ME|SD|RMSE|r|个人均值 MAE|去均值 MAE", details
    )
    fields["timed"] = table("指标|绝对时差|人数|记录|直接迁移|手环 Ridge", timed)
    return fields


def main(out, folder):
    require(Path(folder).name == folder and folder not in ("", ".."), "Invalid folder")
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.labelcolor": GREY,
        }
    )
    ev = verify(out / "eval")
    fit = verify(out / "fit")
    require(ev["fit"] == digest(out / "fit/lock.json"), "Training mismatch")
    audit_info = verify(out / "audit")
    verify(out / "morph")
    for key in ("audit", "morph"):
        require(fit[key] == digest(out / key / "lock.json"), "Audit mismatch")
    test = pd.read_csv(out / "eval/predictions.csv")
    m = (
        pd.read_csv(out / "eval/metrics.csv")
        .set_index(["set", "target", "model", "vs"])
        .sort_index()
    )
    audit = pd.read_csv(out / "audit/replay.csv")
    morph = pd.read_csv(out / "morph/stats.csv")
    grid = pd.read_csv(out / "fit/grid.csv")
    fields = report_fields(m, test)
    # The narrative below belongs to this particular comparison. Do not silently
    # publish it if a later run changes the direction of a primary result.
    for t in TARGETS:
        direct = m.loc["test", t, "adapt", "direct"]
        constant = m.loc["test", t, "adapt", "constant"]
        require(
            direct.delta_hi < 0
            and constant.delta_lo <= 0 <= constant.delta_hi
            and direct.pred_within_sd < direct.reference_within_sd
            and m.loc["validation", t, "flip", "direct"].delta_mae < 0,
            "Results changed. Review this run's narrative before rendering.",
        )
    dev = pd.read_csv(out / "fit/index.csv")
    valid = pd.read_csv(out / "fit/validation.csv")
    train = dev.split.eq("train")
    require(
        len(dev) + len(test) == len(audit) and len(valid) == (~train).sum(),
        "Cohort mismatch",
    )
    fields.update(
        nt=int(train.sum()),
        pt=audit_info["subjects"] - valid.subject.nunique() - test.subject.nunique(),
        nv=len(valid),
        pv=valid.subject.nunique(),
        n=len(test),
        people=test.subject.nunique(),
        all_n=len(audit),
        all_people=audit_info["subjects"],
        inverted=int(audit.invert.sum()),
        median=f"{audit.delta.abs().median():.2f}",
        near=int((audit.delta.abs() <= 60).sum()),
        inside=int((audit.delta.abs() <= 2.5).sum()),
        before=int((audit.delta < 0).sum()),
        after=int((audit.delta > 0).sum()),
        err_band=f"{audit.band_error.max():.2e}",
        err_base=f"{audit.baseline_error.max():.2e}",
        alpha=" / ".join(f"{v:g}" for v in fit["alpha"]),
        offsets=" / ".join(f"{v:+.2f}" for v in fit["offset"]),
        grid=table("正则强度|验证 SBP MAE|验证 DBP MAE", grid.values.tolist()),
        morphology=table(
            "数据|片段数|偏度中位数|正偏比例|上升较陡比例|5 Hz 以上功率占比中位数",
            [
                [
                    name,
                    r.n,
                    f"{r.skew:.3f}",
                    f"{100 * r.positive_skew:.1f}%",
                    f"{100 * r.positive_slope:.1f}%",
                    f"{100 * r.high_power:.3f}%",
                ]
                for name, r in zip(
                    ["AuroraBP", "手环训练", "手环训练取反"],
                    morph.itertuples(),
                    strict=True,
                )
            ],
        ),
        sha=fit["encoder"][:12],
        split=fit["split"][:12],
        model=ev["fit"][:12],
    )
    dest = out / folder
    dest.mkdir(exist_ok=False)
    for key, fig in [
        ("direction", direction(morph, audit, m)),
        ("paired", paired(test, m)),
        ("agreement", agreement(test)),
    ]:
        file = dest / (key + ".png")
        fig.savefig(file, dpi=170)
        plt.close(fig)
        fields[key] = (
            "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
        )
    template = Path(__file__).with_suffix(".html")
    layout = Path(__file__).with_name("transfer_report.html")
    fields["css"] = layout.read_text("utf8").split("<style>")[1].split("</style>")[0]
    html = Template(template.read_text("utf8")).substitute(fields)
    (dest / "index.html").write_text(html, encoding="utf8")
    lock(
        dest,
        ["index.html", "paired.png", "direction.png", "agreement.png"],
        evaluation=digest(out / "eval/lock.json"),
        code=digest(Path(__file__)),
        template=digest(template),
        layout=digest(layout),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", default="report")
    main(**vars(p.parse_args()))
