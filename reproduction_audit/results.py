"""Validate recorded OOF rows and compute fixed-prediction cluster intervals."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from evidence import A, T, save
from sklearn.manifold import TSNE
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

from scripts.stage7 import checkpoints
from scripts.stage7_stats import auc_draws, load
from scripts.stage8_eval import MODELS, paired_rows
from scripts.stage8_train import ROOT, directory
from scripts.train_teacher import digest
from scripts.wrist_eval import binary, splits

PAPER = [
    ("ppgbp", "SBP", 11.92),
    ("ppgbp", "DBP", 6.62),
    ("ppgbp", "HR", 3.90),
    ("dalia", "HR", 13.87),
    ("vv", "SBP", 13.63),
    ("vv", "DBP", 7.03),
    ("sdb", "AHI", 0.640),
    ("wesad", "valence", 0.737),
    ("wesad", "arousal", 0.602),
    ("ecsmp", "TMD", 0.665),
]
MODE = ["5C", "official", "Full", "random"]


def interval(d, col, reg):
    groups = np.unique(d.cluster)
    g = len(groups)
    w = (
        np.random.default_rng(20261216)
        .multinomial(g, np.ones(g) / g, size=10000)
        .astype(float)
    )
    draws = []
    for _, sub in d.groupby("seed"):
        ids = np.searchsorted(groups, sub.cluster)
        y = sub.truth.to_numpy()
        v = sub[col].to_numpy()
        if reg:
            draws.append(
                (w @ np.bincount(ids, weights=abs(y - v), minlength=g))
                / (w @ np.bincount(ids, minlength=g))
            )
        else:
            draws.append(auc_draws(y, v, ids, w))
    x = np.mean(draws, axis=0)
    return *np.nanquantile(x, [0.025, 0.975]), int(np.isfinite(x).sum())


def aggregate(ds, t, d, models, ref):
    metric = mean_absolute_error if t in ["SBP", "DBP", "HR"] else roc_auc_score
    values = []
    for seed, sub in d.groupby("seed"):
        assert (
            set(sub.fold) == set(range(5))
            and sub.groupby("cluster").fold.nunique().max() == 1
        )
        assert not sub.row.duplicated().any()
        v = np.array([metric(sub.truth, sub[k]) for k in models])
        if metric == roc_auc_score:
            assert sub[models].apply(lambda s: s.between(0, 1).all()).all()
        old = ref[(ref.dataset == ds) & (ref.task == t)].set_index("model").loc[models]
        np.testing.assert_allclose(v, old["seed" + str(seed)], atol=1e-10, rtol=0)
        values.append(v)
    assert len(values) == 3
    avg = np.mean(values, axis=0)
    np.testing.assert_allclose(avg, old["mean"], atol=1e-10, rtol=0)
    return dict(zip(models, avg, strict=True))


def verify_wrist(ds, d):
    f = pd.read_csv(f"outputs/stage6/{ds}/windows.csv", dtype={"subject": str})
    if ds != "dalia":
        f = (
            f.groupby(
                ["subject", "period"] if ds == "wesad" else ["subject"], sort=False
            )
            .first()
            .reset_index()
        )
    for seed, fold, tr, te in splits(f.subject.to_numpy()):
        tasks = (
            ["valence", "arousal"]
            if ds == "wesad"
            else ["TMD"]
            if ds == "ecsmp"
            else ["HR"]
        )
        ys = [
            binary(f[k].to_numpy(), tr, ds == "wesad") if k != "HR" else f.HR.to_numpy()
            for k in tasks
        ]
        keep = te & np.isfinite(ys).all(0)
        for k, y in zip(tasks, ys, strict=True):
            sub = d[(d.seed == seed) & (d.fold == fold) & (d.task == k)]
            np.testing.assert_array_equal(sub.row, np.flatnonzero(keep))
            np.testing.assert_allclose(sub.truth, y[keep])
            np.testing.assert_array_equal(sub.subject, f.subject[keep])


def main():
    registry = checkpoints()
    names = [*registry, "random", "official", "5C"]
    r7 = pd.read_csv("docs/results/stage7/summary.csv")
    r8 = pd.read_csv("docs/results/stage8/metrics.csv")
    for seed, keys in [(42, ["S1", "S2", *MODELS]), (142, MODELS), (242, MODELS)]:
        for m in keys:
            p = directory(seed) / m
            last = torch.load(p / "last.pt", map_location="cpu", weights_only=True)
            enc = torch.load(p / "encoder.pt", map_location="cpu", weights_only=True)
            assert last["records"] == json.loads((p / "history.json").read_text())
            assert {int(s["step"]) for s in last["optimizer"]["state"].values()} == {
                6290
            }
            assert all(
                torch.equal(last["model"]["encoder." + k], v)
                for k, v in enc["model"].items()
            )
            if m in MODELS:
                assert (
                    digest(p / "encoder.pt")
                    == json.loads((ROOT / str(seed) / "verified.json").read_text())[m][
                        "sha256"
                    ]
                )
    print("11 training histories and final states matched")
    records = []
    regfig, ra = plt.subplots(4, 3, figsize=(11, 12), layout="constrained")
    clfig, ca = plt.subplots(3, 2, figsize=(8, 9), layout="constrained")
    for ds in ["ppgbp", "dalia", "wesad", "ecsmp"]:
        print(ds, flush=True)
        frame = load(ds, registry)
        if ds != "ppgbp":
            verify_wrist(ds, frame)
        for seed in (42, 142, 242):
            part = paired_rows(
                seed, ds, json.loads((ROOT / str(seed) / "verified.json").read_text())
            )
            for task, df in part.groupby("task"):
                aggregate(ds, task, df, list(MODELS), r8[r8.pretrain == seed])
        for j, (dataset, t, paper) in enumerate(PAPER):
            if ds != dataset:
                continue
            d = frame[frame.task == t]
            reg = j < 6
            avg = aggregate(ds, t, d, names, r7)
            for model in MODE:
                x = avg[model]
                lo, hi, n = interval(d, model, reg)
                loss = (x - paper) * (1 if reg else -1) / paper * 100
                records.append(
                    {
                        "order": j,
                        "dataset": ds,
                        "task": t,
                        "model": model,
                        "metric": "MAE" if reg else "AUROC",
                        "paper": paper,
                        "local": x,
                        "absolute": abs(x - paper),
                        "change": x - paper,
                        "degradation": loss,
                        "lo": lo,
                        "hi": hi,
                        "draws": n,
                        "grade": "SABCD"[np.searchsorted([3, 5, 10, 20], loss)],
                    }
                )
            h = d[d.seed == 42]
            y = h.truth.to_numpy()
            v = h["5C"].to_numpy()
            if reg:
                unit = "bpm" if t == "HR" else "mmHg"
                a, b, c = ra[j]
                lo = min(y.min(), v.min())
                hi = max(y.max(), v.max())
                e = v - y
                for ax, xx, yy in [(a, y, v), (c, (y + v) / 2, e)]:
                    if ds == "dalia":
                        ax.hexbin(
                            xx, yy, gridsize=52, bins="log", mincnt=1, cmap="Blues"
                        )
                    else:
                        ax.scatter(xx, yy, s=7, alpha=0.6)
                a.plot([lo, hi], [lo, hi], "r--", lw=1)
                a.set(
                    title=f"{ds.upper()} {t} · n={len(y)}",
                    xlabel="Observed (" + unit + ")",
                    ylabel="Predicted (" + unit + ")",
                )
                b.hist(e, bins=35)
                b.set(
                    title="Residuals",
                    xlabel="Prediction - observation (" + unit + ")",
                    ylabel="Count",
                )
                for offset in [0, -1.96, 1.96]:
                    c.axhline(
                        e.mean() + offset * e.std(ddof=1),
                        ls="--" if offset else "-",
                        color="firebrick",
                    )
                c.set(
                    title="Bland-Altman",
                    xlabel="Pair mean (" + unit + ")",
                    ylabel="Difference (" + unit + ")",
                )
            else:
                a, b = ca[j - 7]
                fpr, tpr, _ = roc_curve(y, v)
                a.plot(fpr, tpr, label=f"AUC {roc_auc_score(y, v):.3f}")
                a.plot([0, 1], [0, 1], "k--", lw=1)
                a.legend()
                a.set(
                    title=ds.upper() + " " + t,
                    xlabel="False positive rate",
                    ylabel="True positive rate",
                )
                cm = confusion_matrix(y, v >= 0.5)
                b.imshow(cm, cmap="Blues")
                for (i, l), count in np.ndenumerate(cm):
                    b.text(
                        l,
                        i,
                        str(count),
                        ha="center",
                        color="white"
                        if count > cm.min() + 0.55 * (cm.max() - cm.min())
                        else "black",
                    )
                b.set(
                    xticks=[0, 1],
                    yticks=[0, 1],
                    xlabel="Predicted (threshold 0.5)",
                    ylabel="Observed",
                    title="Counts",
                )
        del frame
    regfig.suptitle(
        "5C | OOF split 42 | red: identity / bias and ±1.96 SD | DaLiA: log density"
    )
    clfig.suptitle("5C | OOF split 42 | class probabilities")
    save(regfig, "regression")
    save(clfig, "classification")
    for j in [4, 5, 6]:
        ds, t, p = PAPER[j]
        for m in MODE:
            records.append(
                {
                    "order": j,
                    "dataset": ds,
                    "task": t,
                    "paper": p,
                    "model": m,
                    "grade": "N/A",
                }
            )
    table = pd.DataFrame(records).sort_values("order")
    table.to_csv(T / "comparison.csv", index=False)
    print(table[table.model == "5C"].round(4).to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, rg, label in zip(
        axes[:2],
        [range(4), range(7, 10)],
        ["MAE (BP: mmHg, HR: bpm)", "AUROC"],
        strict=True,
    ):
        for i, m in enumerate(["Paper", "5C", "official"]):
            dat = table[(table.model == (m if i else "5C")) & table.order.isin(rg)]
            values = dat["local" if i else "paper"]
            ax.bar(np.arange(len(rg)) + (i - 1) * 0.25, values, width=0.25, label=m)
        ax.set(
            xticks=np.arange(len(rg)),
            xticklabels=[PAPER[i][0].upper() + "\n" + PAPER[i][1] for i in rg],
            ylabel=label,
        )
        ax.legend(fontsize=8)
    g = table[(table.model == "5C") & table.local.notna()]
    axes[2].barh(
        g.dataset + " " + g.task,
        g.degradation,
        color=np.where(g.degradation > 0, "#b15443", "#12669d"),
    )
    axes[2].set(xlabel="5C degradation (%)", title="Negative favors 5C")
    fig.suptitle("Available tasks only | protocols differ")
    save(fig, "comparison")
    ab = r7[r7.model.isin(["S1", "S2", "S3", "S4", "Full"])]
    ab = (
        ab.groupby(["model", "metric"])["mean"]
        .mean()
        .unstack()
        .loc[["S1", "S2", "S3", "S4", "Full"]]
    )
    ab.to_csv(T / "ablation.csv")
    print(ab)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, k in zip(axes, ["MAE", "AUROC"], strict=True):
        ax.bar(ab.index, ab[k])
        ax.set(
            ylabel=k,
            title="4 regression tasks (mixed units)"
            if k == "MAE"
            else "3 classification tasks",
        )
    fig.suptitle("5B ablation | training seed 42 | available tasks only")
    save(fig, "ablation")
    z = np.load(A / "logs/features.npy")
    v = TSNE(n_components=2, random_state=42, perplexity=30, init="pca").fit_transform(
        z
    )
    folds = (
        pd.read_csv(A / "logs/folds.csv")
        .query("seed==42 and inner==-1")
        .set_index("subject")
        .fold
    )
    order = pd.read_csv(A / "logs/folds.csv").subject.unique()
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for k in range(5):
        pts = v[folds.loc[order].to_numpy() == k]
        ax.scatter(*pts.T, s=12, label=f"Fold {k}")
    ax.legend(fontsize=8)
    ax.set(
        title="5C PPG-BP | 219 subject features | split 42",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    save(fig, "tsne")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
