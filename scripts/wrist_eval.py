"""Grouped frozen-feature evaluation on wrist PPG. Keep predictions local."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.evaluate_5b import models
from scripts.train_5b import DEVICE
from scripts.train_teacher import digest
from scripts.wrist_data import DEST, dalia, ecsmp, wesad

LOADERS = {"wesad": wesad, "ecsmp": ecsmp, "dalia": dalia}


def encoders():
    for name, net in models():
        if name != "5A":
            yield name, net
    path = Path("outputs/5c/encoder.pt")
    yield "5C", load_pretrained(path, sha256=digest(path), device=DEVICE)


def splits(ids):
    people = np.unique(ids)
    for seed in (42, 43, 44):
        for fold, (a, b) in enumerate(
            KFold(5, shuffle=True, random_state=seed).split(people)
        ):
            yield seed, fold, np.isin(ids, people[a]), np.isin(ids, people[b])


def binary(y, train, quantile):
    if not quantile:
        return (y > np.median(y[train])).astype(float)
    lo = np.quantile(y[train], 0.30, method="higher")
    hi = np.quantile(y[train], 0.70, method="lower")
    return np.where(y >= hi, 1.0, np.where(y <= lo, 0.0, np.nan))


def aggregate(name, df, x):
    if name == "dalia":
        return df, x
    keys = ["subject", "period"] if name == "wesad" else ["subject"]
    groups = df.groupby(keys, sort=False)
    return groups.first().reset_index(), np.stack(
        [x[idx].mean(0) for idx in groups.indices.values()]
    )


def score(name, df, x):
    df, x = aggregate(name, df, x)
    ids = df.subject.to_numpy()
    tasks = {"wesad": ["valence", "arousal"], "ecsmp": ["TMD"], "dalia": ["HR"]}[name]
    tables = []
    for seed, fold, train, test in splits(ids):
        if set(ids[train]) & set(ids[test]):
            raise ValueError("Subject leakage")
        if name == "dalia":
            labels = {"HR": df.HR.to_numpy()}
        else:
            labels = {
                k: binary(df[k].to_numpy(), train, name == "wesad") for k in tasks
            }
        valid = np.isfinite(list(labels.values())).all(0)
        a, b = train & valid, test & valid
        if not b.any():
            raise ValueError("Empty fold")
        for task, y in labels.items():
            if task == "HR":
                grid = GridSearchCV(
                    make_pipeline(StandardScaler(), Ridge()),
                    {"ridge__alpha": [0.1, 1, 10, 100]},
                    cv=GroupKFold(4),
                    scoring="neg_mean_squared_error",
                )
                grid.fit(x[a], y[a], groups=ids[a])
                pred = grid.predict(x[b])
            else:
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
                )
                model.fit(x[a], y[a])
                pred = model.predict_proba(x[b])[:, 1]
            tables.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "fold": fold,
                        "task": task,
                        "subject": ids[b],
                        "row": np.flatnonzero(b),
                        "truth": y[b],
                        "prediction": pred,
                    }
                )
            )
    result = pd.concat(tables, ignore_index=True)
    if (
        result.duplicated(["seed", "task", "row"]).any()
        or not np.isfinite(result.prediction).all()
    ):
        raise ValueError("Invalid out-of-fold records")
    return result


@torch.inference_mode()
def evaluate(name):
    out = DEST / name
    out.mkdir(parents=True, exist_ok=True)
    df, signals = LOADERS[name]()
    df.to_csv(out / "windows.csv", index=False)
    print(name, len(df), df.subject.nunique(), flush=True)
    records = []
    for model, net in encoders():
        z = torch.cat(
            [
                net.extract_features(t.to(DEVICE)).cpu()
                for t in torch.from_numpy(signals[:, None]).split(128)
            ]
        ).numpy()
        np.save(out / f"{model}.npy", z)
        with threadpool_limits(limits=1):
            p = score(name, df, z.astype(float))
        if records:
            pd.testing.assert_frame_equal(
                p.drop(columns="prediction"),
                records[0].drop(columns=["prediction", "model"]),
            )
        records.append(p.assign(model=model))
        print(model, len(p), flush=True)
    p = pd.concat(records, ignore_index=True)
    p.to_csv(out / "predictions.csv", index=False)
    rows = []
    for (task, model, seed), t in p.groupby(["task", "model", "seed"]):
        metric = mean_absolute_error if task == "HR" else roc_auc_score
        rows.append(
            [
                task,
                model,
                seed,
                len(t),
                t.subject.nunique(),
                metric(t.truth, t.prediction),
            ]
        )
    scores = pd.DataFrame(
        rows, columns=["task", "model", "seed", "n", "subjects", "score"]
    )
    scores.to_csv(out / "scores.csv", index=False)
    summary = scores.groupby(["task", "model"]).score.agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    print(summary.round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=LOADERS)
    evaluate(parser.parse_args().dataset)
