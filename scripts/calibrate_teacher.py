"""Optional deployment calibration of BN buffers using clean training signals only."""

import json

import numpy as np
import torch

from dna_ppg.models.tfc import load_teacher
from scripts.train_teacher import DATA, DEVICE, OUT, digest, save, split, validate


@torch.no_grad()
def main():
    run = torch.load(OUT / "last.pt", map_location="cpu", weights_only=True)
    x, tr, val = split(DATA)
    meta = run["meta"]
    if meta["data"] != digest(DATA):
        raise ValueError("Dataset changed")
    batch = meta["batch"]
    net = load_teacher(OUT / "best.pt", DEVICE)
    # Residual blocks stay in eval mode, disabling dropout.
    for layer in net.modules():
        if isinstance(layer, torch.nn.BatchNorm1d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    order = np.random.default_rng(42).permutation(tr)
    for i in range(0, len(order) - batch + 1, batch):
        a = x[order[i : i + batch]].to(DEVICE)
        net(a, torch.fft.fft(a).abs())
    loss, acc = validate(net, x, val, batch)
    base = run["history"][0]
    path = OUT / "calibrated.pt"
    save({"model": net.state_dict(), "meta": meta}, path)
    summary = {
        **meta,
        "source": digest(OUT / "best.pt"),
        "sha256": digest(path),
        "val_loss": loss,
        "recall": acc,
        "passed": loss < base["val"] and acc > max(1 / batch, base["recall"]),
    }
    print(summary)
    (OUT / "calibrated.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
