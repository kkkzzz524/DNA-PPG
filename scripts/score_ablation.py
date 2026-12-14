"""Audit matched training and score the five encoders without test-set selection."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.ablate_5b import DEST, EPOCHS, GROUPS
from scripts.evaluate_5b import geometry, probe
from scripts.ppgbp import PAPER, prepare
from scripts.sensitivity import groups_for, variants
from scripts.train_5b import DATA, DEVICE, OUT, verified_teacher
from scripts.train_teacher import digest, split

# Positive delta means the added component increases MAE.
PAIRS = [
    ("S1", "random"),
    ("S3", "random"),
    ("S4", "S3"),
    ("S2", "S1"),
    ("Full", "S4"),
    ("S4", "S1"),
    ("Full", "S2"),
    ("Full", "S3"),
    ("Full", "S1"),
]


def paired(frame, pairs=PAIRS):
    rng = np.random.default_rng(414)
    rows = []
    for task in PAPER:
        wide = (
            frame.loc[frame.target == task]
            .groupby(["group", "subject", "model"])
            .absolute.mean()
            .unstack()
        )
        if wide.isna().any().any():
            raise ValueError("Unpaired subjects")
        for new, control in pairs:
            d = wide[new] - wide[control]
            tab = d.groupby(level=0).agg(["sum", "size"])
            idx = rng.integers(0, len(tab), (10000, len(tab)))
            draws = tab["sum"].to_numpy()[idx].sum(1) / tab["size"].to_numpy()[idx].sum(
                1
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            rows.append([task, new, control, d.mean(), lo, hi, (d < 0).mean()])
    return pd.DataFrame(
        rows,
        columns=[
            "target",
            "new",
            "control",
            "delta",
            "low",
            "high",
            "fraction_improved",
        ],
    )


def audit_training(dest=DEST, names=GROUPS):
    data = digest(DATA)
    teacher = digest(verified_teacher(data))
    manifest = {}
    log = []
    for name in names:
        path = dest / name
        obj = torch.load(path / "encoder.pt", weights_only=True, map_location="cpu")
        meta = obj["meta"]
        state = torch.load(path / "last.pt", weights_only=True, map_location="cpu")
        history = json.loads((path / "history.json").read_text())
        if (
            history != state["records"]
            or len(history) != EPOCHS
            or sum(r["steps"] for r in history) != 6290
        ):
            raise ValueError("Incomplete run")
        if (meta["data"], meta["teacher"], meta["name"], meta["steps"]) != (
            data,
            teacher,
            name,
            6290,
        ):
            raise ValueError("Run mismatch")
        for k, v in obj["model"].items():
            torch.testing.assert_close(
                v, state["model"]["encoder." + k], atol=0, rtol=0
            )
        manifest[name] = {**meta, "sha256": digest(path / "encoder.pt")}
        for r in history:
            log.append([name, r["epoch"], r["order"], *r["loss"]])
    logs = pd.DataFrame(
        log,
        columns=[
            "model",
            "epoch",
            "batch_hash",
            "loss",
            "morph_monitor",
            "phys_monitor",
            "alpha",
        ],
    )
    if (
        logs.groupby("epoch").batch_hash.nunique().max() != 1
        or len({v["init"] for v in manifest.values()}) != 1
    ):
        raise ValueError("Training controls differ")
    logs.to_csv(dest / "training.csv", index=False)
    (dest / "runs.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@torch.inference_mode()
def extract(info, signals, dest=DEST):
    x, _, val = split(DATA)
    order = np.load(OUT / "diagnostic_indices.npy")
    if not np.isin(order, val).all() or len(order) != 2048:
        raise ValueError("Diagnostic cohort changed")
    with np.load(DATA) as data:
        ids = data["ids"][order]
    features = {}
    records = []
    for name in info:
        model = load_pretrained(
            dest / name / "encoder.pt", sha256=info[name]["sha256"], device=DEVICE
        )

        def encode(a, net=model):
            return torch.cat(
                [net.extract_features(t.to(DEVICE)).cpu() for t in a.split(32)]
            )

        records.append({"model": name, **geometry(encode(x[order]), ids)})
        z = encode(torch.from_numpy(signals[:, None])).numpy()
        features[name] = z.reshape(-1, 3, 512).mean(axis=1).astype(float)
    g = pd.DataFrame(records)
    g["gap"] = g.within - g.between
    g.to_csv(dest / "geometry.csv", index=False)
    print(g.round(4).to_string(index=False))
    return features


def summarize(p, dest):
    rows = []
    for (model, seed, task), d in p.groupby(["model", "seed", "target"]):
        rows.append(
            [
                model,
                seed,
                task,
                d.absolute.mean(),
                np.sqrt((d.error**2).mean()),
                r2_score(d.truth, d.prediction),
            ]
        )
    scores = pd.DataFrame(
        rows, columns=["model", "seed", "target", "mae", "rmse", "r2"]
    )
    scores.to_csv(dest / "scores.csv", index=False)
    summary = scores.groupby(["model", "target"]).agg(
        mae=("mae", "mean"), sd=("mae", "std"), rmse=("rmse", "mean"), r2=("r2", "mean")
    )
    summary.to_csv(dest / "summary.csv")
    return summary


def main():
    info = audit_training()
    df, signals, lengths = prepare()
    groups = groups_for(*dict(variants(signals, lengths)).values())
    with threadpool_limits(limits=1):
        features = extract(info, signals)
        np.savez_compressed(DEST / "features.npz", ids=df.id.to_numpy(), **features)
        p = probe(df, groups, features, output=DEST)
    folds = pd.read_csv(DEST / "folds.csv")
    pd.testing.assert_frame_equal(folds, pd.read_csv(OUT / "folds.csv"))
    if folds.groupby(["seed", "fold", "group"]).inner.nunique().max() != 1:
        raise ValueError("Duplicate group leakage")
    keys = ["subject", "target", "seed", "fold", "group"]
    old = pd.read_csv(OUT / "predictions.csv")
    delta = (
        p[p.model == "Full"].set_index(keys).prediction
        - old[old.model == "5B"].set_index(keys).prediction
    ).abs()
    if not np.isfinite(delta).all() or len(p) != 9855:
        raise ValueError("Incomplete OOF predictions")
    p.to_csv(DEST / "predictions.csv", index=False)
    table = paired(pd.concat([p, old[old.model == "random"]], ignore_index=True))
    table.to_csv(DEST / "contrasts.csv", index=False)
    summary = summarize(p, DEST)
    report = {
        "predictions": len(p),
        "prior_full_max_abs": delta.max(),
        "identical_folds": True,
        "same_init_and_batches": True,
    }
    (DEST / "audit.json").write_text(json.dumps(report, indent=2))
    print(report, summary.round(4), table.round(4).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
