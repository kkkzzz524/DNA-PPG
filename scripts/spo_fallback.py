"""Controlled test of train-only SpO2 scale fallback on 5B."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from dna_ppg.alignment import phys_target
from dna_ppg.config import load_config
from dna_ppg.pretraining import PairSampler
from scripts.ablate_5b import DEST, training_spo_scale
from scripts.ablate_5b import main as train
from scripts.evaluate_5b import probe
from scripts.ppgbp import prepare
from scripts.score_ablation import audit_training, extract, paired, summarize
from scripts.sensitivity import groups_for, variants
from scripts.train_5b import BATCH, DATA, DEVICE, OUT, SEED
from scripts.train_teacher import split

RUN = OUT / "spo_fallback"
NAMES = ("Full", "S3", "S4")


@torch.no_grad()
def audit():
    _, tr, _ = split(DATA)
    with np.load(DATA) as d:
        y = torch.from_numpy(d["y"][tr])
        ids = d["ids"][tr].tolist()
    scale = training_spo_scale(y)
    cfg = load_config(Path("configs/official.yaml"))
    sampler = PairSampler(ids, BATCH, SEED, official=True)
    rows = []
    residual = []
    for epoch in range(1, 11):
        sampler.set_epoch(epoch)
        for i, batch in enumerate(sampler):
            labels = y[batch].to(DEVICE)
            for method, value in (("original", None), ("fallback", scale)):
                w = phys_target(labels, cfg, spo_scale=value)
                mass = w.sum(1)
                if method == "fallback" and (mass == 0).any():
                    a = labels[:, [1, 3, 4]]
                    a[a == -1] = torch.nan
                    mad = (a - a.nanmedian(0).values).abs().nanmedian(0).values
                    for j, dim in enumerate(("MBP", "HR", "SpO2")):
                        t = labels.clone()
                        t[:, [1, 3, 4][j]] = 98
                        left = phys_target(t, cfg, spo_scale=scale)[mass == 0].sum(1)
                        residual.append(
                            [epoch, i, dim, float(mad[j]), int((left == 0).sum())]
                        )
                rows.append(
                    [
                        epoch,
                        i,
                        method,
                        len(batch),
                        int((mass == 0).sum()),
                        int((mass <= 0.999).sum()),
                        float(mass.mean()),
                    ]
                )
    frame = pd.DataFrame(
        rows,
        columns=[
            "epoch",
            "batch",
            "method",
            "anchors",
            "zero",
            "low_mass",
            "mean_mass",
        ],
    )
    first = frame.query("epoch==1 and method=='original'")
    if first.zero.sum() != 5752 or first.anchors.sum() != 80512:
        raise ValueError("First epoch does not match original audit")
    pd.DataFrame(
        residual,
        columns=[
            "epoch",
            "batch",
            "constant_dimension",
            "original_mad",
            "remaining_zero",
        ],
    ).to_csv(RUN / "residual.csv", index=False)
    frame.to_csv(RUN / "targets.csv", index=False)
    print(scale, frame.groupby("method")[["anchors", "zero", "low_mass"]].sum())


def evaluate(run=RUN):
    info = audit_training(run, NAMES)
    old = json.loads((DEST / "runs.json").read_text())
    logs = pd.read_csv(DEST / "training.csv")
    new = pd.read_csv(run / "training.csv")
    for name in NAMES:
        for key in ("data", "init", "teacher", "steps", "seed", "batch", "epochs"):
            if old[name][key] != info[name][key]:
                raise ValueError(f"{name} mismatched {key}")
        if (
            logs[logs.model == name].batch_hash.tolist()
            != new[new.model == name].batch_hash.tolist()
        ):
            raise ValueError("Batch order changed")
    df, signals, lengths = prepare()
    groups = groups_for(*dict(variants(signals, lengths)).values())
    with threadpool_limits(limits=1):
        features = extract(info, signals, run)
        np.savez_compressed(run / "features.npz", ids=df.id.to_numpy(), **features)
        p = probe(df, groups, features, output=run)
    pd.testing.assert_frame_equal(
        pd.read_csv(run / "folds.csv"), pd.read_csv(DEST / "folds.csv")
    )
    ref = pd.read_csv(DEST / "predictions.csv")
    ref = ref[ref.model.isin(NAMES)].copy()
    keys = ["model", "seed", "fold", "subject", "group", "target"]
    if (
        len(p) != 5913
        or p.duplicated(keys).any()
        or not np.isfinite(p.prediction).all()
    ):
        raise ValueError("Invalid predictions")
    p["group"] = p["group"].astype("int64")
    pd.testing.assert_series_equal(
        p.set_index(keys).truth.sort_index(),
        ref.set_index(keys).truth.sort_index(),
        check_dtype=False,
    )
    p.to_csv(run / "predictions.csv", index=False)
    print(summarize(p, run).round(4))
    ref.model += " original"
    effects = paired(pd.concat([p, ref]), [(n, n + " original") for n in NAMES])
    effects.to_csv(run / "contrasts.csv", index=False)
    print(effects.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "train", "evaluate"])
    RUN.mkdir(exist_ok=True)
    action = parser.parse_args().action
    if action == "train":
        train(fallback=True)
    elif action == "audit":
        audit()
    else:
        evaluate()
