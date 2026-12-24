"""Train source-only Ridge heads using the supplied AuroraBP subject folds."""

import argparse
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy.signal import resample_poly
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.transfer_split import (
    PARTS,
    PROTOCOL,
    TARGETS,
    digest,
    lock,
    read,
    require,
    verify,
)

FOLDS = range(1, 11)


def subject_table(data):
    master = pd.read_csv(data / "fold_assignments.csv", dtype={"pid": str}).set_index(
        "pid", verify_integrity=True
    )
    require(
        master.test_fold.isin(FOLDS).all()
        and master.validation_fold.isin(FOLDS).all()
        and (master.validation_fold != master.test_fold).all(),
        "Fold assignment",
    )
    for fold in FOLDS:
        for part in PARTS:
            t = pd.read_csv(
                data / f"fold_{fold}" / f"{part}.csv", dtype={"pid": str}
            ).set_index("pid", verify_integrity=True)
            expected = master.loc[mask(master, fold, part), "segments"].sort_index()
            require(
                t.role.eq(part).all()
                and t.cv_fold.eq(fold).all()
                and expected.equals(t.segments.sort_index()),
                "Inconsistent subject manifest",
            )
    return master


def mask(frame, k, part):
    a, b = frame.test_fold == k, frame.validation_fold == k
    return {"test": a, "val": b, "train": ~(a | b)}[part]


def load_source(data):
    master = subject_table(data)
    waves, rows = [], []
    # Each participant has exactly one test copy. Reconstruct all roles by manifest.
    for pid, r in master.sort_index().iterrows():
        files = sorted((data / f"fold_{r.test_fold}" / "test" / pid).glob("*.json"))
        require(len(files) == r.segments, "Segment count")
        for p in files:
            v = read(p)
            x = np.array(v["ppg"], dtype="<f8")
            require(
                v["pid"] == pid
                and x.shape == (250,)
                and np.isfinite(x).all()
                and x.std() > 1e-8,
                "Source wave",
            )
            y = [v[t] for t in TARGETS]
            require(np.isfinite(y).all() and y[0] > y[1] > 0, "Source BP")
            waves.append(x)
            rows.append(
                [
                    pid,
                    p.name,
                    r.test_fold,
                    r.validation_fold,
                    *y,
                    hashlib.sha256(x.tobytes()).hexdigest(),
                ]
            )
    df = pd.DataFrame(
        rows,
        columns=[
            "subject",
            "file",
            "test_fold",
            "validation_fold",
            *TARGETS,
            "wave_hash",
        ],
    )
    require(
        df.groupby("wave_hash").subject.nunique().max() == 1,
        "Cross-subject source duplicate",
    )
    return df, np.stack(waves)


def inputs(waves, fs):
    x = np.asarray(waves, dtype=float)
    require(
        x.ndim == 2 and (fs, x.shape[1]) in [(50, 250), (100, 500), (100, 1000)],
        "Unexpected shape",
    )
    if fs == 100 and x.shape[1] == 500:
        x = resample_poly(x, 1, 2, axis=1)
        fs = 50
    x = resample_poly(x, 125, fs, axis=1)
    sd = x.std(axis=1, keepdims=True)
    require(np.isfinite(x).all() and (sd > 1e-8).all(), "Invalid signal")
    z = (x - x.mean(axis=1, keepdims=True)) / sd
    pad = 1250 - x.shape[1]
    return np.pad(z, ((0, 0), (pad // 2, pad - pad // 2))).astype("float32")


@torch.inference_mode()
def features(x, sha):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_pretrained(Path("checkpoints/dna_ppg.pt"), sha256=sha, device=device)
    batches = torch.from_numpy(x[:, None, :]).split(64)
    z = torch.cat([net.extract_features(b.to(device)).cpu() for b in batches]).numpy()
    require(
        z.shape == (len(x), 512)
        and np.isfinite(z).all()
        and (np.linalg.norm(z, axis=1) > 0).all(),
        "Feature error",
    )
    return z


def macro_errors(errors, ids):
    return (
        pd.DataFrame(np.abs(errors)).groupby(np.asarray(ids)).mean().mean().to_numpy()
    )


def fit_fold(train, y, val, truth, people):
    scaler = StandardScaler().fit(train)
    a, b = scaler.transform(train), scaler.transform(val)
    grid = np.array(PROTOCOL["alpha"], float)
    scores = []
    for alpha in grid:
        model = Ridge(alpha=alpha, solver="cholesky").fit(a, y)
        scores.append(macro_errors(model.predict(b) - truth, people))
    best = grid[np.argmin(scores, axis=0)]
    fitted = Ridge(alpha=best, solver="cholesky").fit(a, y)
    head = {
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "coef": fitted.coef_,
        "bias": fitted.intercept_,
        "alpha": best,
        "baseline": y.mean(axis=0),
    }
    np.testing.assert_allclose(predict(head, val), fitted.predict(b), atol=1e-8)
    return head, np.array(scores)


def predict(head, x):
    return ((np.asarray(x, dtype=float) - head["mean"]) / head["scale"]) @ head[
        "coef"
    ].T + head["bias"]


def train(df, z):
    x = z.astype(float)
    y = df[TARGETS].to_numpy(float)
    oof = np.full_like(y, np.nan)
    base = oof.copy()
    heads, scores = [], []
    for k in FOLDS:
        tr, va, te = [mask(df, k, s).to_numpy() for s in PARTS]
        require(
            np.all(tr.astype(int) + va + te == 1) and np.isnan(oof[te]).all(),
            "Fold overlap",
        )
        head, grid = fit_fold(x[tr], y[tr], x[va], y[va], df.subject[va])
        heads.append(head)
        oof[te] = predict(head, x[te])
        base[te] = head["baseline"]
        for alpha, row in zip(PROTOCOL["alpha"], grid, strict=True):
            scores.append(
                [
                    k,
                    tr.sum(),
                    va.sum(),
                    te.sum(),
                    alpha,
                    *row,
                    *list(head["alpha"] == alpha),
                ]
            )
    require(np.isfinite(oof).all(), "Incomplete out-of-fold predictions")
    table = pd.DataFrame(
        scores,
        columns=[
            "fold",
            "train",
            "val",
            "test",
            "alpha",
            "sbp_mae",
            "dbp_mae",
            "sbp_selected",
            "dbp_selected",
        ],
    )
    return {k: np.stack([h[k] for h in heads]) for k in heads[0]}, table, oof, base


def main(data, root):
    require(verify(root / "split")["protocol"] == PROTOCOL, "Protocol changed")
    sha = read(Path("reference.json"))["sha256"]
    df, waves = load_source(data)
    print(
        "Source",
        waves.shape,
        df.subject.nunique(),
        "repeat rows",
        df.wave_hash.duplicated().sum(),
        flush=True,
    )
    z = features(inputs(waves, 50), sha)
    with threadpool_limits(limits=2):
        heads, scores, oof, base = train(df, z)
    for j, t in enumerate(TARGETS):
        df["pred_" + t] = oof[:, j]
        df["base_" + t] = base[:, j]
    out = root / "source"
    out.mkdir(exist_ok=False)
    df.to_csv(out / "oof.csv", index=False)
    scores.to_csv(out / "grid.csv", index=False)
    np.save(out / "features.npy", z)
    np.savez(out / "heads.npz", **heads)
    lock(
        out,
        ["heads.npz", "features.npy", "oof.csv", "grid.csv"],
        encoder=sha,
        split=digest(root / "split/lock.json"),
        protocol=PROTOCOL,
        assignment=digest(data / "fold_assignments.csv"),
        versions=[
            platform.python_version(),
            torch.__version__,
            sklearn.__version__,
            np.__version__,
            pd.__version__,
            scipy.__version__,
        ],
        code={
            p.name: digest(p)
            for p in (Path(__file__), Path("scripts/transfer_split.py"))
        },
    )
    print(
        "OOF macro MAE",
        macro_errors(oof - df[TARGETS].to_numpy(), df.subject),
        "alphas",
        heads["alpha"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    main(args.data, args.root)
