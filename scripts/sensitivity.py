"""Run with python -m scripts.sensitivity from the project root."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.ppgbp import PAPER, ROOT, prepare

DEST = ROOT / "outputs/sensitivity"
PRIMARY = (0.1, 1.0, 10.0, 100.0)
ALPHAS = PRIMARY + (300.0, 1000.0, 3000.0, 10000.0)
SEEDS = range(20)
REPEATS = (42, 43, 44)


def variants(signals, lengths):
    """Change one operation per variant, keeping acquired samples fixed."""
    yield "base", signals
    normalized, reflected = [], []
    for row, size in zip(signals, lengths.ravel(), strict=True):
        n = (int(size) + 7) // 8
        left = (1250 - n) // 2
        core = row[left : left + n]
        pad = (left, 1250 - n - left)
        normalized.append(np.pad((core - core.mean()) / core.std(), pad))
        reflected.append(np.pad(core, pad, mode="reflect"))
    yield "renorm", np.stack(normalized)
    yield "reflect", np.stack(reflected)


def groups_for(*arrays):
    groups = np.arange(len(arrays[0]) // 3)
    for x in arrays:
        seen = {}
        for j, row in enumerate(x):
            a = j // 3
            b = seen.setdefault(row.tobytes(), a)
            groups[groups == groups[a]] = groups[b]
    return groups


@torch.inference_mode()
def extract(views):
    lock = json.loads((ROOT / "reference.json").read_text("utf8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_pretrained(
        ROOT / "checkpoints/dna_ppg.pt", sha256=lock["sha256"], device=device
    )
    result = {}
    for name, x in views.items():
        batches = [net(t.to(device)) for t in torch.from_numpy(x[:, None]).split(32)]
        for k, layer in enumerate(("dense", "pool")):
            z = torch.cat([pair[k] for pair in batches]).cpu().numpy()
            result[f"{name}_{layer}"] = z.reshape(-1, 3, 512).mean(1).astype(float)
    return result


def splits(df, groups):
    for seed in SEEDS:
        tr, te = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
                df, groups=groups
            )
        )
        yield "holdout", seed, 0, tr, te
    for seed in REPEATS:
        cv = GroupKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(df, groups=groups)):
            yield "nested", seed, fold, tr, te
    test = df.split.to_numpy() == "test"
    yield "original", 42, 0, np.flatnonzero(~test), np.flatnonzero(test)


def predict_grid(x, y, tr, te):
    scaler = StandardScaler().fit(x[tr])
    a, b = scaler.transform(x[tr]), scaler.transform(x[te])
    return np.stack([Ridge(alpha=v).fit(a, y[tr]).predict(b) for v in ALPHAS])


def run(df, groups, features):
    y = df[list(PAPER)].to_numpy(float)
    records = []
    assignments = []
    for mode, seed, fold, tr, te in splits(df, groups):
        if set(groups[tr]) & set(groups[te]):
            raise ValueError("Outer leakage")
        inner = list(GroupKFold(4).split(tr, groups=groups[tr]))
        labels = np.full(len(df), -1)
        for i, (a, b) in enumerate(inner):
            labels[tr[b]] = i
        assignments.extend(
            (mode, seed, fold, s, g, v)
            for s, g, v in zip(df.id, groups, labels, strict=True)
        )
        errors = []
        outer = []
        for x in features.values():
            scores = []
            for a, b in inner:
                preds = predict_grid(x, y, tr[a], tr[b])
                scores.append(((preds - y[tr[b]]) ** 2).mean(axis=1))
            errors.append(np.mean(scores, axis=0))
            outer.append(predict_grid(x, y, tr, te))
        errors = np.stack(errors)
        outer = np.stack(outer)
        for k, target in enumerate(PAPER):
            best = errors[:, : len(PRIMARY), k].argmin(axis=1)
            winner = errors[:, : len(PRIMARY), k].min(1).argmin()
            choices = [(j, name, best[j]) for j, name in enumerate(features)]
            base = list(features).index("base_dense")
            choices.append((base, "wide", errors[base, :, k].argmin()))
            for j, name, idx in choices:
                records.append(
                    pd.DataFrame(
                        {
                            "mode": mode,
                            "seed": seed,
                            "fold": fold,
                            "target": target,
                            "variant": name,
                            "alpha": ALPHAS[idx],
                            "selected": j == winner and name != "wide",
                            "inner_mse": errors[j, idx, k],
                            "subject": df.id.to_numpy()[te],
                            "truth": y[te, k],
                            "prediction": outer[j, idx, :, k],
                            "median": np.median(y[tr, k]),
                        }
                    )
                )
    pd.DataFrame(
        assignments, columns=["mode", "seed", "fold", "subject", "group", "inner"]
    ).to_csv(DEST / "splits.csv", index=False)
    return pd.concat(records, ignore_index=True)


def summarize(p):
    p = pd.concat([p, p[p.selected].assign(variant="auto")], ignore_index=True)
    p["absolute"] = (p.prediction - p.truth).abs()
    p["baseline"] = (p["median"] - p.truth).abs()
    scores = (
        p.groupby(["mode", "seed", "target", "variant"])
        .agg(
            mae=("absolute", "mean"),
            baseline=("baseline", "mean"),
            n=("subject", "size"),
        )
        .reset_index()
    )
    scores["delta"] = scores.mae - scores.target.map(PAPER)
    return scores


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    df, x, lengths = prepare()
    views = dict(variants(x, lengths))
    groups = groups_for(*views.values())
    features = extract(views)
    np.savez_compressed(DEST / "features.npz", ids=df.id.to_numpy(), **features)
    with threadpool_limits(limits=1):
        results = run(df, groups, features)
    results.to_csv(DEST / "predictions.csv", index=False)
    scores = summarize(results)
    scores.to_csv(DEST / "scores.csv", index=False)
    print(scores.groupby(["mode", "target", "variant"]).mae.mean().unstack().round(3))


if __name__ == "__main__":
    main()
