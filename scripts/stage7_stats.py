"""Cluster-paired contrasts for frozen 5B experiments, with task-wise bands."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.stage7 import CONTROLS, DEST, FAMILIES, OUT, ROOT, check_rows, checkpoints

PAIRS = [
    ("S4", "S3"),
    ("S2", "S1"),
    ("Full", "S4"),
    ("S4", "S1"),
    ("Full", "S2"),
    ("Full", "S1"),
]
PAIRS += [
    (f"{prefix}-{name}", name) for prefix in "ABC" for name in ("S3", "S4", "Full")
]
DRAWS = 10000


def read(path):
    return pd.read_csv(path, dtype={"subject": str})


def ppgbp():
    parts = []
    for prefix, folder in FAMILIES.items():
        p = read(OUT / folder / "predictions.csv")
        if prefix:
            p["model"] = prefix + "-" + p.model
        parts.append(p)
        pd.testing.assert_frame_equal(
            read(OUT / folder / "folds.csv"), read(OUT / "folds.csv")
        )
    ref = read(OUT / "predictions.csv")
    parts.extend([ref[ref.model != "5B"], read(OUT.parent / "5c/predictions.csv")])
    data = pd.concat(parts).rename(columns={"target": "task"})
    data["row"] = data.subject
    if data.groupby(["seed", "group"]).fold.nunique().max() != 1:
        raise ValueError("Duplicate waveform leakage")
    return data


def load(dataset, registry):
    if dataset == "ppgbp":
        data = ppgbp()
        raw = {
            m: p.sort_values(["seed", "task", "row"]) for m, p in data.groupby("model")
        }
    else:
        ref = read(DEST / dataset / "predictions.csv")
        raw = {m: ref[ref.model == m] for m in CONTROLS}
        for model, (_, sha) in registry.items():
            frame = read(ROOT / dataset / f"{model}.csv.gz")
            if not frame.sha.eq(sha).all():
                raise ValueError("Wrong encoder")
            raw[model] = frame.drop(columns="sha")
    if set(raw) != set(registry) | set(CONTROLS):
        raise ValueError("Model set mismatch")
    base = raw["Full"]
    wide = base[["subject", "fold", "seed", "row", "task", "truth"]].reset_index(
        drop=True
    )
    wide["cluster"] = base["group" if dataset == "ppgbp" else "subject"].to_numpy()
    for name, p in raw.items():
        check_rows(p, base)
        if dataset == "ppgbp":
            np.testing.assert_array_equal(p.group, base.group)
        wide[name] = p.prediction.to_numpy()
    return wide


def auc_draws(y, pred, ids, weights):
    """Count weighted positive-negative pairs, half credit for ties."""
    pos, neg = y == 1, y == 0
    a, b = weights[:, ids[pos]], weights[:, ids[neg]]
    denom = a.sum(1) * b.sum(1)
    pair = pred[pos, None] - pred[None, neg]
    num = ((a @ ((pair > 0) + 0.5 * (pair == 0))) * b).sum(1)
    return np.divide(num, denom, out=np.full(len(num), np.nan), where=denom > 0)


def analyze(dataset, task, df, names, draws=DRAWS, *, contrasts=PAIRS):
    classification = task in ("arousal", "valence", "TMD")
    metric = roc_auc_score if classification else mean_absolute_error
    groups = np.unique(df.cluster)
    rng = np.random.default_rng(742)
    w = rng.multinomial(
        len(groups), np.ones(len(groups)) / len(groups), size=draws
    ).astype(float)
    scores = []
    resamples = []
    macro = []
    if set(df.seed) != {42, 43, 44}:
        raise ValueError("Incomplete seeds")
    for _, d in df.groupby("seed"):
        y = d.truth.to_numpy()
        ids = np.searchsorted(groups, d.cluster.to_numpy())
        pred = d[names].to_numpy()
        scores.append([metric(y, col) for col in pred.T])
        if classification:
            r = np.column_stack([auc_draws(y, col, ids, w) for col in pred.T])
            macro.append([np.nan] * len(names))
        else:
            errors = np.abs(pred - y[:, None])
            sums = np.zeros((len(groups), len(names)))
            np.add.at(sums, ids, errors)
            counts = np.bincount(ids, minlength=len(groups))
            r = (w @ sums) / (w @ counts)[:, None]
            macro.append(
                pd.DataFrame(errors)
                .groupby(d.subject.to_numpy())
                .mean()
                .mean()
                .to_numpy()
            )
        resamples.append(r)
    scores = np.array(scores)
    samples = np.mean(resamples, axis=0)
    samples = samples[np.isfinite(samples).all(1)]
    if len(samples) < 0.95 * draws:
        raise ValueError("Insufficient valid cluster draws")
    sign = 1 if classification else -1
    pairs = np.array([[names.index(a), names.index(b)] for a, b in contrasts])

    def difference(x):
        return sign * (x[:, pairs[:, 0]] - x[:, pairs[:, 1]])

    point = difference(scores).mean(0)
    effects = difference(samples)
    low, high = np.quantile(effects, [0.025, 0.975], axis=0)
    sd = effects.std(0, ddof=1)
    critical = np.quantile((np.abs(effects - point) / sd.clip(min=1e-12)).max(1), 0.95)
    span = critical * sd
    records = []
    for j, (new, base) in enumerate(contrasts):
        records.append(
            {
                "dataset": dataset,
                "task": task,
                "new": new,
                "base": base,
                "gain": point[j],
                "low": low[j],
                "high": high[j],
                "sim_low": point[j] - span[j],
                "sim_high": point[j] + span[j],
                "positive_seeds": int((difference(scores)[:, j] > 0).sum()),
                "valid_draws": len(samples),
            }
        )
    summary = pd.DataFrame(scores.T, columns=["seed42", "seed43", "seed44"])
    summary = summary.assign(
        dataset=dataset,
        task=task,
        model=names,
        metric="AUROC" if classification else "MAE",
        mean=scores.mean(0),
        sd=scores.std(0, ddof=1),
        person_mae=np.mean(macro, axis=0),
        subjects=df.subject.nunique(),
        predictions=len(df),
    )
    return summary, pd.DataFrame(records)


def main():
    registry = checkpoints()
    names = [*registry, *CONTROLS]
    summaries = []
    contrasts = []
    for dataset in ("ppgbp", "wesad", "ecsmp", "dalia"):
        wide = load(dataset, registry)
        for task, d in wide.groupby("task"):
            summary, results = analyze(dataset, task, d, names)
            summaries.append(summary)
            contrasts.append(results)
            print(dataset, task, len(d), flush=True)
    scores = pd.concat(summaries)
    effects = pd.concat(contrasts)
    if len(scores) != 119 or len(effects) != 105:
        raise ValueError("Incomplete experiment")
    scores.to_csv(ROOT / "summary.csv", index=False)
    effects.to_csv(ROOT / "effects.csv", index=False)
    (ROOT / "audit.json").write_text(
        json.dumps(
            {
                "sha256": {k: v[1] for k, v in registry.items()},
                "predictions": int(scores.predictions.sum()),
                "matched_models": len(registry),
                "draws": DRAWS,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
