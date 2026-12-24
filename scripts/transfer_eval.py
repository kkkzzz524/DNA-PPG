"""Locked external evaluation with paired participant bootstrap. Never fits a model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.transfer_source import FOLDS, features, inputs, predict
from scripts.transfer_split import (
    PROTOCOL,
    SEED,
    TARGETS,
    digest,
    lock,
    require,
    verify,
)


def evaluate(root):
    split, source = root / "split", root / "source"
    plan = verify(split)
    meta = verify(source)
    require(
        plan["protocol"] == meta["protocol"] == PROTOCOL
        and meta["split"] == digest(split / "lock.json"),
        "Protocol or split mismatch",
    )
    for name, h in meta["code"].items():
        require(digest(Path("scripts") / name) == h, "Training code changed")
    rows = pd.read_csv(split / "samples.csv")
    ids = pd.read_csv(split / "people.csv").set_index("subject", verify_integrity=True)
    require(
        rows.subject.map(ids.split).equals(rows.split) and rows.wave_hash.is_unique,
        "Invalid partition",
    )
    use = rows.split == "test"
    wrist = rows.loc[use, ["subject", "delta", *TARGETS]].reset_index(drop=True)
    waves = np.load(split / "signals.npy", mmap_mode="r")[use]
    require(
        wrist.subject.nunique() == plan["counts"]["test"]["people"]
        and len(waves) == plan["counts"]["test"]["rows"],
        "Unexpected test size",
    )
    records = []
    with np.load(source / "heads.npz") as archive:
        heads = [{key: archive[key][i - 1] for key in archive.files} for i in FOLDS]
    for variant, x in [("center5", waves[:, 250:750]), ("full10", waves)]:
        z = features(inputs(x, 100), meta["encoder"])
        estimates = np.stack([predict(h, z) for h in heads])
        require(np.isfinite(estimates).all(), "Nonfinite BP estimate")
        table = wrist.copy()
        for j, t in enumerate(TARGETS):
            table["pred_" + t] = estimates[:, :, j].mean(axis=0)
            table["base_" + t] = np.mean([h["baseline"][j] for h in heads])
        records.append(table.assign(variant=variant))
    return pd.concat(records, ignore_index=True)


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def metrics(df, target, model):
    y = df[target].to_numpy()
    p = df[model + "_" + target].to_numpy()
    e = p - y
    base = df["base_" + target].to_numpy() - y
    g = (
        pd.DataFrame(
            {"abs": abs(e), "err": e, "base": abs(base)}, index=df.subject.to_numpy()
        )
        .groupby(level=0)
        .mean()
    )
    indices = np.random.default_rng(SEED).integers(
        len(g), size=(PROTOCOL["bootstrap"], len(g))
    )
    boot = g["abs"].to_numpy()[indices].mean(axis=1)
    lo, hi = interval(boot)
    diff = g["abs"] - g["base"]
    dl, dh = interval(diff.to_numpy()[indices].mean(axis=1))
    return {
        "target": target,
        "model": model,
        "n": len(y),
        "people": len(g),
        "macro_mae": g["abs"].mean(),
        "lo": lo,
        "hi": hi,
        "delta_mae": diff.mean(),
        "delta_lo": dl,
        "delta_hi": dh,
        "subject_mean_mae": g.err.abs().mean(),
        "mae": abs(e).mean(),
        "me": e.mean(),
        "sd": e.std(ddof=1),
        "rmse": np.sqrt(np.mean(e**2)),
        "r": np.corrcoef(y, p)[0, 1] if np.ptp(p) and np.ptp(y) else np.nan,
        "true_mean": y.mean(),
        "pred_mean": p.mean(),
        "true_sd": y.std(ddof=1),
        "pred_sd": p.std(ddof=1),
    }


def summarize(source, wrist):
    primary = wrist[wrist.variant == "center5"]
    near = primary.delta.abs() <= 60
    groups = {
        "Aurora": source,
        "center5": primary,
        "full10": wrist[wrist.variant == "full10"],
        "near": primary[near],
        "far": primary[~near],
    }
    records = []
    bands = []
    for name, df in groups.items():
        if not len(df):
            continue
        for t in TARGETS:
            for model in ("pred", "base"):
                records.append({"set": name, **metrics(df, t, model)})
            if name in ("Aurora", "center5"):
                cut = [120, 140] if t == "sbp" else [80, 90]
                for i, (lo, hi) in enumerate(
                    zip([-np.inf, *cut], [*cut, np.inf], strict=True)
                ):
                    s = df[(df[t] >= lo) & (df[t] < hi)]
                    if len(s):
                        e = s["pred_" + t] - s[t]
                        bands.append(
                            {
                                "set": name,
                                "target": t,
                                "band": i,
                                "lower": lo,
                                "upper": hi,
                                "people": s.subject.nunique(),
                                "n": len(s),
                                "me": e.mean(),
                                "mae": abs(e).mean(),
                            }
                        )
    folds = []
    for k, g in source.groupby("test_fold"):
        for t in TARGETS:
            e = (g["pred_" + t] - g[t]).abs()
            folds.append(
                {
                    "fold": k,
                    "target": t,
                    "mae": e.mean(),
                    "macro_mae": e.groupby(g.subject).mean().mean(),
                    "n": len(g),
                    "people": g.subject.nunique(),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(bands), pd.DataFrame(folds)


def main(root):
    wrist = evaluate(root)
    source = pd.read_csv(root / "source/oof.csv", dtype={"subject": str})
    stats, bands, folds = summarize(source, wrist)
    dest = root / "eval"
    dest.mkdir(exist_ok=False)
    names = ["predictions.csv", "metrics.csv", "bands.csv", "folds.csv"]
    for table, name in zip([wrist, stats, bands, folds], names, strict=True):
        table.to_csv(dest / name, index=False)
    lock(
        dest,
        names,
        source=digest(root / "source/lock.json"),
        evaluation=digest(Path(__file__)),
    )
    print(
        stats.loc[
            (stats.model == "pred") | (stats.set == "center5"),
            [
                "set",
                "target",
                "model",
                "people",
                "n",
                "macro_mae",
                "lo",
                "hi",
                "delta_mae",
                "delta_lo",
                "delta_hi",
                "mae",
                "me",
                "sd",
                "r",
                "pred_sd",
                "true_sd",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
