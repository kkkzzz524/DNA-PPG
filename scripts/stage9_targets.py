"""Replay first-epoch target matrices on the exact historical 5B/5C training IDs."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dna_ppg.alignment import phys_target, training_scales
from dna_ppg.config import load_config
from dna_ppg.pretraining import PairSampler
from scripts.train_5b import verified_teacher
from scripts.train_teacher import digest

OUT = Path("outputs/stage9")
CASES = ("original", "stable", "normalized", "fallback")


@torch.no_grad()
def replay(run):
    src = Path("data") / run / "vital.npz"
    verified_teacher(digest(src), Path("outputs") / run)
    with np.load(src) as archive:
        ids = archive["ids"]
        held = (
            archive["held_ids"]
            if "held_ids" in archive
            else np.random.default_rng(42).permutation(np.unique(ids))[:19]
        )
        tr = np.flatnonzero(~np.isin(ids, held))
        y = torch.from_numpy(archive["y"][tr])
    scales = training_scales(y)
    cfg = load_config(Path("configs/official.yaml"))
    sampler = PairSampler(ids[tr].tolist(), 128, 42, official=True)
    sampler.set_epoch(1)
    rows = []
    for i, idx in enumerate(sampler):
        labels = y[idx]
        for case in CASES:
            target = phys_target(
                labels,
                cfg,
                mode="normalized" if case == "fallback" else case,
                mad_fallback=scales if case == "fallback" else None,
            )
            mass = target.sum(1)
            err = (mass - 1).abs()
            if (
                not torch.isfinite(target).all()
                or (target < 0).any()
                or target.diag().any()
            ):
                raise RuntimeError("Invalid target")
            if case in ("normalized", "fallback") and err.max() > 1e-6:
                raise RuntimeError("Row normalization failed")
            if case == "original":
                ref = target
            rows.append(
                [
                    run,
                    case,
                    i,
                    len(labels),
                    int((mass == 0).sum()),
                    int((mass < 0.99).sum()),
                    float(err.max()),
                    int((target.max(1).values > 0.99).sum()),
                    int(((target - ref).abs().sum(1) > 1e-5).sum()),
                ]
            )
    print(run, "training SD", scales.tolist(), flush=True)
    return pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "method",
            "batch",
            "anchors",
            "zero",
            "below_099",
            "max_error",
            "peak_gt_099",
            "changed_l1_gt_1e_05",
        ],
    )


def main():
    torch.set_num_threads(1)
    table = pd.concat([replay("5b"), replay("5c")])
    agg = table.groupby(["cohort", "method"], sort=False).agg(
        batches=("batch", "size"),
        anchors=("anchors", "sum"),
        zero=("zero", "sum"),
        below_099=("below_099", "sum"),
        max_error=("max_error", "max"),
        peak_gt_099=("peak_gt_099", "sum"),
        changed=("changed_l1_gt_1e_05", "sum"),
    )
    baseline = agg.xs("original", level="method")
    if baseline["zero"].tolist() != [5752, 12855]:
        raise ValueError("First-epoch baseline differs from audit")
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / "batches.csv", index=False)
    agg.to_csv(OUT / "targets.csv")
    print(agg.to_string())


if __name__ == "__main__":
    main()
