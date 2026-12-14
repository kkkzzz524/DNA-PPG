"""Matched physiological target experiments, with explicit control checks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dna_ppg.alignment import phys_target
from dna_ppg.config import load_config
from dna_ppg.pretraining import PairSampler
from scripts.ablate_5b import main as train
from scripts.plot_spo_fallback import main as plot
from scripts.spo_fallback import evaluate
from scripts.train_5b import BATCH, DATA, DEVICE, OUT, SEED
from scripts.train_teacher import split

TITLES = {"stable": "Zero-row repair", "adaptive": "Adaptive physiology"}


@torch.no_grad()
def audit(mode):
    cfg = load_config(Path("configs/official.yaml"))
    _, tr, _ = split(DATA)
    with np.load(DATA) as d:
        y = torch.from_numpy(d["y"][tr]).to(DEVICE)
        ids = d["ids"][tr].tolist()
    sampler = PairSampler(ids, BATCH, SEED, official=True)
    rows = []
    for epoch in range(1, 11):
        sampler.set_epoch(epoch)
        for i, batch in enumerate(sampler):
            x = y[batch]
            ref = phys_target(x, cfg)
            w = phys_target(x, cfg, mode=mode)
            ok = ref.sum(1) > 0
            if mode == "stable" and not torch.equal(ref[ok], w[ok]):
                raise ValueError("Nonzero rows changed")
            if not torch.isfinite(w).all() or w.diag().any() or (w.sum(1) == 0).any():
                raise ValueError("Invalid targets")
            for key, target in [("original", ref), (mode, w)]:
                mass = target.sum(1)
                rows.append(
                    [
                        epoch,
                        i,
                        key,
                        len(x),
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
    stats = frame.groupby("method")[["anchors", "zero", "low_mass"]].sum()
    if stats.loc["original", "zero"] != 57200:
        raise ValueError("Unexpected baseline")
    frame.to_csv(OUT / mode / "targets.csv", index=False)
    print(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=TITLES)
    parser.add_argument("action", choices=["audit", "train", "evaluate", "all"])
    args = parser.parse_args()
    mode = args.mode
    run = OUT / mode
    run.mkdir(exist_ok=True)
    if args.action in ("audit", "all"):
        audit(mode)
    if args.action in ("train", "all"):
        train(mode=mode)
    if args.action in ("evaluate", "all"):
        evaluate(run)
        plot(run, mode, TITLES[mode])


if __name__ == "__main__":
    main()
