"""Aggregate repeated student fits, keeping split and training variability separate."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.stage8_eval import MODELS, PAIRS, ROOT, SEEDS, TASKS, directory, verify

DEST = Path("docs/results/stage8")
KEY = ["dataset", "task"]
SPLITS = ["seed42", "seed43", "seed44"]


def summarize(scores, effects):
    tasks = {(d, t) for d, names in TASKS.items() for t in names}
    for table, columns, values in [
        (scores, ["model"], [(model,) for model in MODELS]),
        (effects, ["new", "base"], PAIRS),
    ]:
        expected = {(d, t, s, *v) for d, t in tasks for s in SEEDS for v in values}
        actual = table[KEY + ["pretrain"] + columns]
        if (
            actual.duplicated().any()
            or set(actual.itertuples(index=False, name=None)) != expected
        ):
            raise ValueError("Incomplete or duplicated experiment")
    if not np.isfinite(scores[SPLITS].to_numpy()).all():
        raise ValueError("Non-finite metric")
    np.testing.assert_allclose(
        scores[SPLITS].mean(axis=1), scores["mean"], atol=1e-10, rtol=0
    )
    summary = (
        scores.groupby(KEY + ["model", "metric"])
        .agg(
            average=("mean", "mean"),
            training_sd=("mean", "std"),
            split_sd=("sd", "mean"),
        )
        .reset_index()
    )
    wide = scores.set_index(KEY + ["pretrain", "model"])
    rows = []
    for (dataset, task, new, base), part in effects.groupby(KEY + ["new", "base"]):
        a = wide.loc[(dataset, task, slice(None), new), :].sort_index()
        b = wide.loc[(dataset, task, slice(None), base), :].sort_index()
        sign = 1 if a.metric.iloc[0] == "AUROC" else -1
        diff = sign * (a[SPLITS].to_numpy() - b[SPLITS].to_numpy())
        gains = diff.mean(1)
        np.testing.assert_allclose(
            gains, part.sort_values("pretrain").gain, rtol=0, atol=1e-10
        )
        rows.append(
            {"dataset": dataset, "task": task, "new": new, "base": base}
            | {f"gain_{s}": g for s, g in zip(SEEDS, gains, strict=True)}
            | {
                "mean_gain": gains.mean(),
                "training_sd": gains.std(ddof=1),
                "positive_runs": int((gains > 0).sum()),
                "positive_cells": int((diff > 0).sum()),
            }
        )
    return summary, pd.DataFrame(rows)


def plot(results):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), layout="constrained")
    colors = ["#0069ae", "#cd501f", "#6f45af"]
    labels = ["S4 vs S3", "Full vs S4", "Full vs S3"]
    for ax, (d, t) in zip(
        axes.flat, [(ds, task) for ds in TASKS for task in TASKS[ds]], strict=False
    ):
        tab = (
            results[(results.dataset == d) & (results.task == t)]
            .set_index(["new", "base"])
            .loc[list(PAIRS)]
        )
        ax.axvline(0, color="#95a2b3", lw=1)
        for j, s in enumerate(SEEDS):
            ax.scatter(
                tab[f"gain_{s}"],
                np.arange(3) + (j - 1) * 0.14,
                s=48,
                c=colors[j],
                label=f"Seed {s}",
            )
        ax.scatter(
            tab.mean_gain, np.arange(3), marker="D", s=22, c="#172033", label="Mean"
        )
        ax.set_yticks(range(3), labels)
        ax.set_ylim(2.5, -0.5)
        ax.set_title(f"{d.upper()}  /  {t}", fontweight="bold", pad=12)
        ax.set_xlabel(
            "MAE reduction (bpm)"
            if t == "HR"
            else "MAE reduction (mmHg)"
            if d == "ppgbp"
            else "AUROC increase"
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.17)
    legend = axes.flat[-1]
    legend.axis("off")
    legend.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="center",
        frameon=False,
        fontsize=13,
    )
    fig.suptitle(
        "Student pretraining sensitivity   /   Positive gains favor the first model",
        fontsize=17,
    )
    fig.savefig(DEST / "gains.png", dpi=175)
    plt.close(fig)


def main():
    tables = {k: [] for k in ("metrics", "effects", "geometry", "training")}
    audit = {}
    for seed in SEEDS:
        folder = ROOT / str(seed)
        info = verify(seed)
        if json.loads((folder / "verified.json").read_text()) != info:
            raise ValueError("Encoder changed after evaluation")
        audit[seed] = info
        for key, frames in tables.items():
            source = folder if key in ("metrics", "effects") else directory(seed)
            frame = pd.read_csv(source / f"{key}.csv")
            if "model" in frame:
                frame = frame[frame.model.isin(MODELS)]
            if "pretrain" in frame and not frame.pretrain.eq(seed).all():
                raise ValueError("Incorrect seed")
            frames.append(frame.assign(pretrain=seed))
    out = {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}
    training = out["training"]
    if (
        len(training) != 90
        or training.duplicated(["pretrain", "model", "epoch"]).any()
        or training.groupby(["pretrain", "epoch"]).batch_hash.nunique().ne(1).any()
        or training.batch_hash.nunique() != 30
        or not np.isfinite(training.loss).all()
        or len({audit[s]["Full"]["init"] for s in SEEDS}) != 3
    ):
        raise ValueError("Unmatched training streams")
    out["summary"], out["contrasts"] = summarize(out["metrics"], out["effects"])
    DEST.mkdir(exist_ok=True, parents=True)
    for k, table in out.items():
        table.to_csv(DEST / f"{k}.csv", index=False)
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2))
    plot(out["contrasts"])
    print(out["contrasts"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
