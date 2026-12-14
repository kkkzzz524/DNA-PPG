"""Recompute integrity and split checks from local stage 5B artifacts."""

import hashlib
import json

import numpy as np
import pandas as pd

from scripts.ppgbp import PAPER
from scripts.sensitivity import DEST, REPEATS
from scripts.train_5b import DATA, OUT, digest, verified_teacher


def require(condition, message):
    if not condition:
        raise ValueError(message)


def data_quality(data=DATA, out=OUT):
    m = pd.read_csv(out / "manifest.csv")
    with np.load(data) as d:
        x = d["x"]
        require(
            x.shape == (len(m), 1, 1250) and np.isfinite(x).all(), "Invalid windows"
        )
        require(np.array_equal(m.subject, d["ids"]), "ID mismatch")
        require(np.allclose(m.start, d["start"]), "Time mismatch")
        require(
            np.allclose(x.mean(2), 0, atol=1e-6)
            and np.allclose(x.std(2), 1, atol=1e-6),
            "Normalization",
        )
        m["hash"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in x]
        labels = np.isfinite(d["y"]).sum(0).tolist()
    for col in ["subject", "hash"]:
        require(m.groupby(col).validation.nunique().max() == 1, "Cross-split leakage")
    require(m.groupby("subject").start.diff().min() >= 9.999, "Overlapping windows")
    return {
        "segments": len(m),
        "unique": m["hash"].nunique(),
        "labels": labels,
        "subjects": m.groupby("validation").subject.nunique().tolist(),
        "train_held": m.groupby("validation").size().tolist(),
    }


def audit():
    report = data_quality()
    report["teacher"] = digest(verified_teacher(digest(DATA)))
    report["encoder"] = digest(OUT / "encoder.pt")
    folds = pd.read_csv(OUT / "folds.csv")
    require(
        folds.groupby(["seed", "fold", "group"]).inner.nunique().max() == 1,
        "Inner leakage",
    )
    original = pd.read_csv(DEST / "splits.csv").query("mode=='nested'")
    keys = ["seed", "fold", "subject"]
    pd.testing.assert_frame_equal(
        folds.set_index(keys).sort_index(),
        original.drop(columns="mode").set_index(keys).sort_index(),
    )
    p = pd.read_csv(OUT / "predictions.csv")
    require(len(p) == len(REPEATS) * 219 * 3 * len(PAPER), "Missing prediction")
    joined = p.merge(folds, on=keys, validate="many_to_one")
    require(len(joined) == len(p) and joined.inner.eq(-1).all(), "Non-test prediction")
    require(
        p.groupby(["seed", "target", "subject"]).model.nunique().eq(3).all(), "Unpaired"
    )
    require(np.isfinite(p.prediction).all(), "Invalid prediction")
    prev = pd.read_csv(DEST / "predictions.csv").query(
        "mode=='nested' and variant=='base_dense'"
    )
    keys += ["target"]
    delta = (
        prev.set_index(keys).prediction
        - p.query("model=='official'").set_index(keys).prediction
    ).abs()
    require(delta.notna().all() and delta.max() < 1e-4, "Published probe drift")
    report["official_max_delta"] = delta.max()
    report["predictions"] = len(p)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    audit()
