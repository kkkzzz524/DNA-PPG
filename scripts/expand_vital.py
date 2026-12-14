"""Train 5C on additional VitalDB subjects; preserve the 5B holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.audit_5b import data_quality
from scripts.evaluate_5b import geometry, probe
from scripts.ppgbp import prepare
from scripts.score_ablation import paired, summarize
from scripts.sensitivity import groups_for, variants
from scripts.train_5b import DATA, DEVICE, OUT, run, verified_teacher
from scripts.train_teacher import digest, split

EXPANDED = Path("data/5c/vital.npz")
DEST = Path("outputs/5c")


def audit():
    DEST.mkdir(parents=True, exist_ok=True)
    _, _, old = split(DATA)
    _, _, val = split(EXPANDED)
    if not np.array_equal(old, val):
        raise ValueError("Holdout changed")
    with np.load(DATA) as original, np.load(EXPANDED) as d:
        for field in ("x", "ids", "start", "y"):
            src = original[field]
            if not np.array_equal(d[field][: len(src)], src, equal_nan=True):
                raise ValueError("5B prefix mismatch")
        ids = d["ids"]
        pd.DataFrame(
            {
                "subject": ids,
                "start": d["start"],
                "validation": np.isin(np.arange(len(ids)), val),
            }
        ).to_csv(DEST / "manifest.csv", index=False)
    report = data_quality(EXPANDED, DEST)
    if report["unique"] != report["segments"] or report["segments"] < 199000:
        raise ValueError("Unexpected cohort")
    report["sha256"] = digest(EXPANDED)
    (DEST / "cohort.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


@torch.inference_mode()
def evaluate():
    path = DEST / "encoder.pt"
    meta = torch.load(path, map_location="cpu", weights_only=True)["meta"]
    signature = digest(EXPANDED)
    if meta["data"] != signature or meta["teacher"] != digest(
        verified_teacher(signature, DEST)
    ):
        raise ValueError("Model provenance mismatch")
    net = load_pretrained(path, sha256=digest(path), device=DEVICE)

    def encode(x):
        return torch.cat(
            [net.extract_features(t.to(DEVICE)).cpu() for t in x.split(32)]
        )

    order = np.load(OUT / "diagnostic_indices.npy")
    x, _, val = split(EXPANDED)
    if not np.isin(order, val).all():
        raise ValueError("Diagnostic leakage")
    with np.load(EXPANDED) as d:
        g = geometry(encode(x[order]), d["ids"][order])
    pd.DataFrame([{"model": "5C", **g}]).to_csv(DEST / "geometry.csv", index=False)
    df, signals, lengths = prepare()
    groups = groups_for(*dict(variants(signals, lengths)).values())
    feat = (
        encode(torch.from_numpy(signals[:, None]))
        .numpy()
        .reshape(-1, 3, 512)
        .mean(1)
        .astype(float)
    )
    with threadpool_limits(limits=1):
        p = probe(df, groups, {"5C": feat}, output=DEST)
    pd.testing.assert_frame_equal(
        pd.read_csv(DEST / "folds.csv"), pd.read_csv(OUT / "folds.csv")
    )
    if (
        len(p) != 1971
        or p.duplicated(["seed", "subject", "target"]).any()
        or not np.isfinite(p.prediction).all()
    ):
        raise ValueError("Invalid OOF predictions")
    p.to_csv(DEST / "predictions.csv", index=False)
    combined = pd.concat([pd.read_csv(OUT / "predictions.csv"), p])
    effects = paired(combined, [("5C", k) for k in ("5B", "official", "random")])
    effects.to_csv(DEST / "contrasts.csv", index=False)
    print(g, summarize(combined, DEST).round(4), effects.round(4), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "tfc", "dna", "evaluate", "all"])
    action = parser.parse_args().action
    audit()
    for stage, epochs in [("tfc", 4), ("dna", 10)]:
        if action in (stage, "all"):
            run(
                stage,
                epochs,
                (DEST / f"{stage}_last.pt").exists(),
                data=EXPANDED,
                out=DEST,
            )
    if action in ("evaluate", "all"):
        evaluate()
