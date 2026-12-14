"""Matched representation diagnostics and nested PPG-BP linear probes."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from dna_ppg.models import ResNet1D, load_pretrained
from scripts.ppgbp import PAPER, ROOT, prepare
from scripts.sensitivity import PRIMARY, groups_for, predict_grid, splits, variants
from scripts.train_5b import DATA, DEVICE, OUT, SEED, verified_teacher
from scripts.train_teacher import digest, split

NAMES = ("random", "official", "5B")


def models():
    torch.manual_seed(SEED)
    yield "random", ResNet1D().to(DEVICE).eval().requires_grad_(False)
    official = json.loads((ROOT / "reference.json").read_text())
    yield (
        "official",
        load_pretrained(
            ROOT / "checkpoints/dna_ppg.pt", sha256=official["sha256"], device=DEVICE
        ),
    )
    pilot = ROOT / "outputs/dna_pilot"
    yield (
        "5A",
        load_pretrained(
            pilot / "encoder.pt",
            sha256=json.loads((pilot / "audit.json").read_text())["encoder_sha256"],
            device=DEVICE,
        ),
    )
    artifact = OUT / "encoder.pt"
    state = torch.load(artifact, map_location="cpu", weights_only=True)
    if state["meta"]["teacher"] != digest(verified_teacher(digest(DATA))):
        raise ValueError("Unverified student provenance")
    last = torch.load(OUT / "dna_last.pt", map_location="cpu", weights_only=True)
    for k, v in state["model"].items():
        torch.testing.assert_close(last["model"]["encoder." + k], v, rtol=0, atol=0)
    yield "5B", load_pretrained(artifact, sha256=digest(artifact), device=DEVICE)


def geometry(z, ids):
    z = z.double()
    centered = z - z.mean(0)
    power = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0)
    if power.sum() == 0:
        raise ValueError("Constant features")
    p = power / power.sum()
    norm = F.normalize(z)
    sim = norm @ norm.T
    i, j = torch.triu_indices(len(z), len(z), 1)
    same = ids[i.numpy()] == ids[j.numpy()]
    values = sim[i, j]
    return {
        "mean_cos": float(values.mean()),
        "within": float(values[same].mean()),
        "between": float(values[~same].mean()),
        "rank": float(torch.exp(-torch.special.xlogy(p, p).sum())),
        "pc1": float(p.max()),
        "centered_energy": float(centered.square().sum() / z.square().sum()),
    }


@torch.inference_mode()
def extract(df, signals):
    x, tr, val = split(DATA)
    ids = np.load(DATA)["ids"]
    if set(ids[tr]) & set(ids[val]):
        raise ValueError("VitalDB identity leakage")
    order = np.random.default_rng(77).permutation(val)[:2048]
    np.save(OUT / "diagnostic_indices.npy", order)
    metrics = []
    features = {}
    for name, net in models():

        def encode(waves, model=net):
            return torch.cat(
                [model.extract_features(a.to(DEVICE)).cpu() for a in waves.split(32)]
            )

        metrics.append({"model": name, **geometry(encode(x[order]), ids[order])})
        if name in NAMES:
            z = encode(torch.from_numpy(signals[:, None])).numpy()
            features[name] = z.reshape(len(df), 3, 512).mean(1).astype(float)
    pd.DataFrame(metrics).to_csv(OUT / "geometry.csv", index=False)
    np.savez(OUT / "features.npz", ids=df.id.to_numpy(), **features)
    return features


def probe(df, groups, features, *, output=None):
    if output is None:
        output = OUT
    y = df[list(PAPER)].to_numpy(float)
    records = []
    assignments = []
    for mode, seed, fold, tr, te in splits(df, groups):
        if mode != "nested":
            continue
        if set(groups[tr]) & set(groups[te]):
            raise ValueError("Test leakage")
        inner = list(GroupKFold(4).split(tr, groups=groups[tr]))
        labels = np.full(len(df), -1)
        for i, (a, b) in enumerate(inner):
            labels[tr[b]] = i
        assignments.extend(
            (seed, fold, s, g, v) for s, g, v in zip(df.id, groups, labels, strict=True)
        )
        for name, x in features.items():
            errors = []
            for a, b in inner:
                preds = predict_grid(x, y, tr[a], tr[b])[: len(PRIMARY)]
                errors.append(((preds - y[tr[b]]) ** 2).mean(axis=1))
            best = np.mean(errors, axis=0).argmin(axis=0)
            fitted = predict_grid(x, y, tr, te)
            for k, target in enumerate(PAPER):
                records.append(
                    pd.DataFrame(
                        {
                            "model": name,
                            "seed": seed,
                            "fold": fold,
                            "target": target,
                            "subject": df.id.to_numpy()[te],
                            "group": groups[te],
                            "truth": y[te, k],
                            "prediction": fitted[best[k], :, k],
                            "alpha": PRIMARY[best[k]],
                            "baseline": np.median(y[tr, k]),
                        }
                    )
                )
    pd.DataFrame(
        assignments, columns=["seed", "fold", "subject", "group", "inner"]
    ).to_csv(output / "folds.csv", index=False)
    p = pd.concat(records, ignore_index=True)
    p["error"] = p.prediction - p.truth
    p["absolute"] = p.error.abs()
    if (
        len(p) != len(df) * 3 * len(features) * len(PAPER)
        or p.duplicated(["seed", "model", "target", "subject"]).any()
    ):
        raise ValueError("Incomplete out-of-fold predictions")
    return p


def contrasts(p):
    """Paired bootstrap of fixed out-of-fold errors, keeping duplicates together."""
    rng = np.random.default_rng(414)
    result = []
    for task in PAPER:
        wide = (
            p[p.target == task]
            .groupby(["group", "subject", "model"])
            .absolute.mean()
            .unstack()
        )
        for comparator in ("random", "official"):
            diff = wide["5B"] - wide[comparator]
            stats = diff.groupby(level=0).agg(["sum", "size"])
            indices = rng.integers(0, len(stats), (10000, len(stats)))
            draws = stats["sum"].to_numpy()[indices].sum(1) / stats["size"].to_numpy()[
                indices
            ].sum(1)
            low, high = np.quantile(draws, [0.025, 0.975])
            result.append([task, comparator, diff.mean(), low, high])
    return pd.DataFrame(
        result, columns=["target", "reference", "delta", "lower", "upper"]
    )


def main():
    df, signals, lengths = prepare()
    groups = groups_for(*dict(variants(signals, lengths)).values())
    with threadpool_limits(limits=1):
        features = extract(df, signals)
        p = probe(df, groups, features)
        p.to_csv(OUT / "predictions.csv", index=False)
        rows = []
        for (seed, task, name), d in p.groupby(["seed", "target", "model"]):
            rows.append(
                [
                    seed,
                    task,
                    name,
                    d.absolute.mean(),
                    np.sqrt(np.mean(d.error**2)),
                    r2_score(d.truth, d.prediction),
                    np.mean(abs(d.truth - d.baseline)),
                ]
            )
        s = pd.DataFrame(
            rows, columns=["seed", "target", "model", "mae", "rmse", "r2", "median_mae"]
        )
        s.to_csv(OUT / "scores.csv", index=False)
        agg = s.groupby(["target", "model"]).agg(
            mae=("mae", "mean"),
            sd=("mae", "std"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            baseline=("median_mae", "mean"),
        )
        agg.to_csv(OUT / "summary.csv")
        paired = contrasts(p)
        paired.to_csv(OUT / "contrasts.csv", index=False)
        print(agg.round(4), paired.round(4))


if __name__ == "__main__":
    main()
