"""Subject-level PPG-BP probe. Run from the project root."""

import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from scipy.signal import cheby2, filtfilt, resample_poly
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    PredefinedSplit,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dna_ppg.models import load_pretrained

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/ppgbp"
URL = "https://ndownloader.figshare.com/files/9441097"
MD5 = "3b8eae44f45799aeb3c5f55af8589828"
PAPER = {"SBP": 11.92, "DBP": 6.62, "HR": 3.90}
SEED = 42


def archive():
    path = ROOT / "data/raw/ppgbp.zip"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != MD5:
        raise ValueError("Figshare checksum mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    return zipfile.ZipFile(io.BytesIO(data))


def preprocess(x: np.ndarray) -> np.ndarray:
    """Match the upstream z-score and pyPPG waveform branch at 1000 Hz."""
    if x.size not in (2100, 4200) or not np.isfinite(x).all() or x.std() < 1e-8:
        raise ValueError("Invalid PPG segment")
    b, a = cheby2(4, 20, [0.5, 12], btype="bandpass", fs=1000)
    filtered = filtfilt(b, a, (x - x.mean()) / x.std())
    smooth = filtfilt(np.ones(50) / 50, [1.0], filtered)
    y = resample_poly(smooth, 1, 8)
    pad = 1250 - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2)).astype(np.float32)


def partition(ids: np.ndarray) -> np.ndarray:
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate subject")
    train, rest = train_test_split(ids, test_size=0.4, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)
    return np.select(
        [np.isin(ids, train), np.isin(ids, val), np.isin(ids, test)],
        ["train", "val", "test"],
        default="unknown",
    )


def prepare():
    with archive() as z:
        df = pd.read_excel(
            io.BytesIO(z.read("Data File/PPG-BP dataset.xlsx")),
            header=1,
            usecols=[
                "subject_ID",
                "Systolic Blood Pressure(mmHg)",
                "Diastolic Blood Pressure(mmHg)",
                "Heart Rate(b/m)",
            ],
        )
        df.columns = ["id", *PAPER]
        if len(df) != 219 or not np.isfinite(df.to_numpy()).all():
            raise ValueError("Unexpected label table")
        df["split"] = partition(df.id.to_numpy())
        signals = []
        lengths = []
        for subject in df.id:
            for segment in range(1, 4):
                x = np.asarray(
                    z.read(f"Data File/0_subject/{subject}_{segment}.txt").split(),
                    dtype=float,
                )
                signals.append(preprocess(x))
                lengths.append(len(x))
    return df, np.stack(signals), np.reshape(lengths, (-1, 3))


@torch.inference_mode()
def encode(signals):
    lock = json.loads((ROOT / "reference.json").read_text("utf8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_pretrained(
        ROOT / "checkpoints/dna_ppg.pt", sha256=lock["sha256"], device=device
    )
    batches = torch.from_numpy(signals[:, None, :]).split(32)
    features = torch.cat(
        [model.extract_features(batch.to(device)).cpu() for batch in batches]
    ).numpy()
    if features.shape != (657, 512) or not np.isfinite(features).all():
        raise ValueError("Invalid features")
    return features.reshape(219, 3, 512)


def folds(df, signals):
    """Group connected subjects by identical processed segments."""
    groups = np.arange(len(df))
    seen = {}
    for i, row in enumerate(signals):
        owner = i // 3
        previous = seen.setdefault(row.tobytes(), owner)
        if (df.split.iloc[owner] == "test") != (df.split.iloc[previous] == "test"):
            raise ValueError("Repeated segment across test boundary")
        groups[groups == groups[owner]] = groups[previous]
    dev = np.flatnonzero(df.split != "test")
    fold = np.full(len(df), -1)
    for number, (_, held) in enumerate(GroupKFold(4).split(dev, groups=groups[dev])):
        fold[dev[held]] = number
    return fold


def evaluate(df, features):
    train = np.flatnonzero(df.split == "train")
    val = np.flatnonzero(df.split == "val")
    test = np.flatnonzero(df.split == "test")
    dev = np.r_[train, val]
    predictions = df.iloc[test].copy()
    metrics = []
    for name, reference in PAPER.items():
        y = df[name].to_numpy(dtype=float)
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]},
            cv=PredefinedSplit(df.fold.to_numpy()[dev]),
            scoring="neg_mean_squared_error",
            error_score="raise",
        )
        search.fit(features[dev], y[dev])
        pred = search.predict(features[test])
        err = pred - y[test]
        predictions[name + "_pred"] = pred
        predictions[name + "_error"] = err
        mae = np.abs(err).mean()
        ci = np.quantile(
            np.random.default_rng(SEED).choice(np.abs(err), (10000, len(test))).mean(1),
            [0.025, 0.975],
        )
        baseline = np.abs(y[test] - np.median(y[dev])).mean()
        metrics.append(
            {
                "target": name,
                "alpha": search.best_params_["ridge__alpha"],
                "MAE": mae,
                "lower": ci[0],
                "upper": ci[1],
                "paper": reference,
                "delta": mae - reference,
                "median_baseline": baseline,
                "RMSE": np.sqrt(np.mean(err**2)),
                "ME": err.mean(),
                "SD": err.std(ddof=1),
                "R2": r2_score(y[test], pred),
            }
        )
    return predictions, pd.DataFrame(metrics)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, signals, lengths = prepare()
    print(df.split.value_counts())
    df["fold"] = folds(df, signals)
    df[["id", "split", "fold"]].to_csv(OUT / "splits.csv", index=False)
    encoded = encode(signals)
    features = encoded.mean(axis=1).astype(float)
    np.savez_compressed(
        OUT / "processed.npz",
        ids=df.id.to_numpy(),
        lengths=lengths,
        signals=signals.reshape(219, 3, 1250),
        segments=encoded,
        features=features,
    )
    predictions, metrics = evaluate(df, features)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
