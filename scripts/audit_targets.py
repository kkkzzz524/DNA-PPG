"""Measure actual neighbor mass on the fixed first training epoch."""

import json
from pathlib import Path

import numpy as np
import torch

from dna_ppg.alignment import morph_target, phys_target
from dna_ppg.config import load_config
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler
from scripts.ablate_5b import DEST
from scripts.train_5b import BATCH, DATA, DEVICE, SEED, verified_teacher
from scripts.train_teacher import digest, split


@torch.no_grad()
def main():
    x, tr, _ = split(DATA)
    cfg = load_config(Path("configs/official.yaml"))
    net = load_teacher(verified_teacher(digest(DATA)), DEVICE)
    with np.load(DATA) as d:
        ids = torch.from_numpy(d["ids"][tr])
        y = torch.from_numpy(d["y"][tr])
    sampler = PairSampler(ids.tolist(), BATCH, SEED, official=True)
    sampler.set_epoch(1)
    results = []
    for batch in sampler:
        feat = net.features(x[tr[batch]].to(DEVICE))
        names = ids[batch].to(DEVICE)
        cross = names[:, None] != names[None, :]
        target = morph_target(names, feat, cfg)
        phys = phys_target(y[batch].to(DEVICE), cfg)
        spo = y[batch, 4].to(DEVICE)
        flat = (spo - spo.nanmedian()).abs().nanmedian() == 0
        mass = phys.sum(1)
        masked = y[batch].to(DEVICE).clone()
        masked[torch.isfinite(spo), 4] = 98.0
        no_spo = phys_target(masked, cfg).sum(1)
        results.append(
            torch.stack(
                [
                    ((target > 0) & cross).sum(1).float(),
                    (target * cross).sum(1),
                    (phys * cross).sum(1),
                    mass.square() / phys.square().sum(1).clamp_min(1e-20),
                    mass,
                    flat.expand_as(mass).float(),
                    no_spo,
                ],
                dim=1,
            )
        )
    stats = torch.cat(results).cpu().numpy()
    valid = stats[:, 4] > 0.999
    flat = stats[:, 5] > 0
    report = {
        "anchors": len(stats),
        "zero_constant_valid_spo": int((stats[:, 6] == 0).sum()),
        "zero": int((stats[:, 4] == 0).sum()),
        "low_mass": int((~valid).sum()),
        "flat_spo_batches": int(flat.sum() // BATCH),
        "zero_in_flat": int(((stats[:, 4] == 0) & flat).sum()),
    }
    for i, key in enumerate(
        [
            "soft_neighbors",
            "soft_cross_mass",
            "phys_cross_mass",
            "phys_effective_neighbors",
        ]
    ):
        col = stats[valid, i] if i >= 2 else stats[:, i]
        report[key] = [float(col.mean()), float(np.median(col))]
    print(report)
    (DEST / "targets.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
