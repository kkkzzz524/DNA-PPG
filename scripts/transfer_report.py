"""Recreate local-only charts and a portable offline report from locked outputs."""

import argparse
import base64
from pathlib import Path
from string import Template

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.transfer_source import FOLDS, features, inputs, predict
from scripts.transfer_split import TARGETS, digest, lock, require, verify

INK = "#152d49"
TEAL = "#007d78"
RED = "#c4492d"
GREY = "#64788e"
LABELS = ["收缩压  SBP", "舒张压  DBP"]
SETS = {
    "Aurora": "源域折外",
    "center5": "手环中央 5 秒",
    "full10": "手环完整 10 秒",
    "near": "时差 ≤60 秒",
    "far": "时差 >60 秒",
}


def chart(rows=1, h=3.7):
    fig, axes = plt.subplots(rows, 2, figsize=(11.6, h), layout="constrained")
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e4ebf0", linewidth=0.8)
        ax.tick_params(length=0, pad=7, labelcolor=GREY)
    return fig, axes


def comparison(m):
    fig, axes = chart(h=3.3)
    for t, title, ax in zip(TARGETS, LABELS, axes, strict=True):
        ax.set_title(title, loc="left", pad=14)
        for i, (name, model, c) in enumerate(
            [
                ("Aurora", "base", GREY),
                ("Aurora", "pred", TEAL),
                ("center5", "base", GREY),
                ("center5", "pred", RED),
                ("full10", "pred", INK),
            ]
        ):
            r = m.loc[name, t, model]
            ax.plot([r.lo, r.hi], [i, i], lw=2.5, color=c)
            ax.scatter(r.macro_mae, i, s=58, color=c, zorder=3, edgecolor="white")
            ax.text(
                r.hi + 0.6, i, f"{r.macro_mae:.2f}", va="center", color=c, weight="bold"
            )
        ax.set_yticks(
            range(5),
            ["源域均值", "源域 Ridge", "手环均值基线", "手环 5 秒", "手环 10 秒"],
        )
        ax.set_ylim(4.55, -0.6)
        ax.set_xlim(0, 48 if t == "sbp" else 25)
        ax.set_xlabel("按人等权 MAE 及 95% 区间（mmHg）")
        ax.grid(axis="y", visible=False)
    return fig


def agreement(d):
    fig, axes = chart(2, 7.5)
    for j, t in enumerate(TARGETS):
        y, p = d[t], d["pred_" + t]
        e = p - y
        lo, hi = min(p.min(), y.min()) - 3, max(p.max(), y.max()) + 3
        ax = axes[0, j]
        ax.set_title(LABELS[j] + f"    r = {y.corr(p):.3f}", loc="left")
        ax.scatter(y, p, color=TEAL, s=18, alpha=0.56, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], color=INK, ls="--", lw=1)
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="参考值（mmHg）",
            ylabel="预测值（mmHg）",
        )
        ax = axes[1, j]
        ax.set_title("Bland–Altman    " + t.upper(), loc="left")
        ax.scatter((p + y) / 2, e, s=17, color=INK, alpha=0.48, edgecolors="none")
        ax.set(xlabel="预测与参考的均值（mmHg）", ylabel="预测值 − 参考值（mmHg）")
        for k in (-1.96, 0, 1.96):
            v = e.mean() + k * e.std()
            c = RED if not k else GREY
            ax.axhline(v, color=c, ls="--" if k else "-", lw=1.2)
            ax.text(
                0.99,
                v,
                f"{v:+.1f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                color=c,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
            )
        ax.margins(y=0.12)
    return fig


def shifts(source, wrist, drift):
    fig, axes = chart(2, 6.5)
    for j, t in enumerate(TARGETS):
        ax = axes[0, j]
        bins = np.histogram_bin_edges(
            np.r_[source["pred_" + t] - source[t], wrist["pred_" + t] - wrist[t]],
            bins=32,
        )
        for frame, c, label in [(source, TEAL, "源域折外"), (wrist, RED, "手环 5 秒")]:
            e = frame["pred_" + t] - frame[t]
            ax.hist(
                e,
                bins=bins,
                weights=np.ones(len(e)) * 100 / len(e),
                histtype="step",
                color=c,
                lw=2,
                label=label,
            )
        ax.set_title(LABELS[j], loc="left")
        ax.set(xlabel="逐条误差（mmHg）", ylabel="所占比例（%）")
        ax.legend(frameon=False)
    ax = axes[1, 0]
    ax.plot(np.sort(drift), color=TEAL, lw=2)
    ax.axhline(0.5, color=GREY, ls="--")
    ax.set(xlabel="按偏移量排序的特征维度", ylabel="绝对均值差 / 源域标准差")
    ax.set_title("冻结特征的分布偏移", loc="left")
    ax = axes[1, 1]
    for t, c, label in zip(TARGETS, [RED, INK], LABELS, strict=True):
        z = wrist["pred_" + t] - wrist[t]
        values = z.abs().groupby(wrist.subject).mean().sort_values()
        ax.plot(
            np.arange(1, len(values) + 1),
            values,
            color=c,
            marker="o",
            ms=4,
            label=label,
        )
    ax.set(xlabel="各指标分别按个人 MAE 升序排列", ylabel="个人 MAE（mmHg）")
    ax.set_title("测试组个体差异", loc="left")
    ax.legend(frameon=False)
    return fig


def table(headers, rows):
    df = pd.DataFrame(rows, columns=headers.split("|"))
    return (
        "<div class='scroll'>"
        + df.to_html(index=False, border=0, float_format=lambda x: f"{x:.2f}")
        + "</div>"
    )


def ci(v, l, h):
    return f"{v:.2f} [{l:.2f}, {h:.2f}]"


def tables(m, bands, plan):
    results = []
    errors = []
    for (name, t, model), r in m.iterrows():
        if model != "pred":
            continue
        results.append(
            [
                SETS[name],
                t.upper(),
                int(r.people),
                int(r.n),
                ci(r.macro_mae, r.lo, r.hi),
                m.loc[name, t, "base"].macro_mae,
                ci(r.delta_mae, r.delta_lo, r.delta_hi),
            ]
        )
        if name in ("Aurora", "center5", "full10"):
            errors.append(
                [
                    SETS[name],
                    t.upper(),
                    r.mae,
                    r.subject_mean_mae,
                    r.me,
                    r.sd,
                    r.rmse,
                    f"{r.r:.3f}",
                ]
            )
    by_band = []
    for r in bands.itertuples():
        if r.set == "center5":
            label = (
                f"< {r.upper:g}"
                if r.band == 0
                else f"≥ {r.lower:g}"
                if r.band == 2
                else f"[{r.lower:g}, {r.upper:g})"
            )
            by_band.append([r.target.upper(), label, r.people, r.n, r.me, r.mae])
    splits = [
        [name, plan["counts"][key]["people"], plan["counts"][key]["rows"], use]
        for name, key, use in [
            ("训练", "train", "保留给后续适配"),
            ("验证", "val", "保留给后续选参"),
            ("测试", "test", "本次冻结推理"),
        ]
    ]
    return {
        "results": table(
            "场景|指标|人数|条数|等权 MAE [95% CI]|均值基线|模型减基线 [95% CI]",
            results,
        ),
        "errors": table("场景|指标|逐条 MAE|个人均值 MAE|ME|SD|RMSE|r", errors),
        "bands": table("指标|参考值区间|人数|条数|ME|MAE", by_band),
        "splits": table("手环划分|受试者|片段|用途", splits),
    }


def main(root, folder="report"):
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": GREY,
            "font.size": 10,
        }
    )
    split, src, ev = [root / k for k in ("split", "source", "eval")]
    plan, meta, audit = map(verify, (split, src, ev))
    require(
        audit["source"] == digest(src / "lock.json")
        and meta["split"] == digest(split / "lock.json"),
        "Mixed runs",
    )
    source = pd.read_csv(src / "oof.csv", dtype={"subject": str})
    wrist = pd.read_csv(ev / "predictions.csv").query('variant=="center5"')
    samples = pd.read_csv(split / "samples.csv")
    test = samples.split == "test"
    require(
        wrist.subject.tolist() == samples.subject[test].tolist(), "Test order mismatch"
    )
    np.testing.assert_allclose(wrist[TARGETS], samples.loc[test, TARGETS])
    x = np.load(src / "features.npy").astype(float)
    w = np.load(split / "signals.npy")[test, 250:750]
    z = features(inputs(w, 100), meta["encoder"]).astype(float)
    with np.load(src / "heads.npz") as h:
        predictions = [predict({k: h[k][i - 1] for k in h.files}, z) for i in FOLDS]
    np.testing.assert_allclose(
        np.mean(predictions, axis=0), wrist[["pred_sbp", "pred_dbp"]], atol=1e-4
    )
    drift = abs(z.mean(0) - x.mean(0)) / x.std(0)
    m = pd.read_csv(ev / "metrics.csv").set_index(["set", "target", "model"])
    bands = pd.read_csv(ev / "bands.csv")
    require(
        Path(folder).name == folder and folder not in ("", ".."), "Invalid report name"
    )
    out = root / folder
    out.mkdir(exist_ok=False)
    pd.DataFrame({"abs_shift": drift}).to_csv(out / "shift.csv", index=False)
    fields = tables(m, bands, plan)
    for name, fig in [
        ("comparison", comparison(m)),
        ("agreement", agreement(wrist)),
        ("shift", shifts(source, wrist, drift)),
    ]:
        path = out / (name + ".png")
        fig.savefig(path, dpi=175, facecolor="white")
        plt.close(fig)
        fields[name] = (
            "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        )
    for t in TARGETS:
        r = m.loc["center5", t, "pred"]
        a = m.loc["Aurora", t, "pred"]
        high = bands.query("target==@t and band==2 and set=='center5'").iloc[0]
        fields[t] = f"{r.macro_mae:.2f}"
        fields[t + "note"] = (
            f"源域 {a.macro_mae:.2f}，外部 {r.macro_mae:.2f}。外部相对基线差值 "
            f"{ci(r.delta_mae, r.delta_lo, r.delta_hi)} mmHg，"
            + (
                "区间跨零，差异方向尚不确定。"
                if r.delta_lo <= 0 <= r.delta_hi
                else "区间整体高于零，误差高于基线。"
                if r.delta_lo > 0
                else "区间低于零，误差低于基线。"
            )
            + f"手环参考均值为 {r.true_mean:.2f}，预测均值为 {r.pred_mean:.2f}。"
            + f"参考值 ≥{high.lower:g} 的 {int(high.n)} 条记录平均偏差为 {high.me:+.2f} mmHg。"
        )
    for key, left, right in [
        ("length", "full10", "center5"),
        ("timing", "near", "far"),
    ]:
        fields[key] = " / ".join(
            f"{m.loc[left, t, 'pred'].macro_mae - m.loc[right, t, 'pred'].macro_mae:+.2f}"
            for t in TARGETS
        )
    fields.update(plan["decisions"])
    fields.update(
        total=plan["total"],
        audited=plan["audited"],
        matched=plan["matched"],
        missing=plan["total"] - plan["audited"],
        source_n=len(source),
        source_people=source.subject.nunique(),
        people=wrist.subject.nunique(),
        n=len(wrist),
        drift_n=int((drift > 0.5).sum()),
        median=f"{np.median(drift):.2f}",
        sha=meta["encoder"][:12],
        frozen=digest(src / "lock.json")[:12],
    )
    template = Path(__file__).with_suffix(".html")
    html = Template(template.read_text("utf8")).substitute(fields)
    (out / "index.html").write_text(html, encoding="utf8")
    lock(
        out,
        ["index.html", "comparison.png", "agreement.png", "shift.png", "shift.csv"],
        evaluation=digest(ev / "lock.json"),
        template=digest(template),
        code=digest(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", default="report")
    args = parser.parse_args()
    main(args.root, args.folder)
