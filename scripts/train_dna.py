"""Train the dual branch student after verifying the local TF-C artifact."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dna_ppg.config import load_config
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler, Student, train_step
from scripts.train_teacher import DATA, DEVICE, OUT, digest, save, split

DEST = Path("outputs/dna_pilot")


def teacher_path():
    meta = json.loads((OUT / "calibrated.json").read_text())
    path = OUT / "calibrated.pt"
    if (
        not meta["passed"]
        or meta["source"] != digest(OUT / "best.pt")
        or meta["sha256"] != digest(path)
        or meta["data"] != digest(DATA)
    ):
        raise ValueError("TF-C validation or artifact identity check failed")
    return path


def schedule(step, total):
    progress = step / total
    if progress < 0.05:
        return 0.001 * progress / 0.05
    return 0.0005 * (1 + math.cos(math.pi * (progress - 0.05) / 0.95))


def run(epochs, batch, profile, resume):
    teacher = load_teacher(teacher_path(), DEVICE)
    cfg = load_config(Path(f"configs/{profile}.yaml"))
    x, train, _ = split(DATA)
    with np.load(DATA) as data:
        ids = torch.from_numpy(data["ids"][train])
        y = torch.from_numpy(data["y"][train])
    x = x[train]
    sampler = PairSampler(ids.tolist(), batch, official=profile == "official")
    if epochs < 1 or not len(sampler):
        raise ValueError("No complete batches")
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = Student(cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    meta = {
        "teacher": digest(teacher_path()),
        "epochs": epochs,
        "batch": batch,
        "profile": profile,
        "config": cfg.model_dump(),
        "steps": epochs * len(sampler),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "last.pt"
    logs = []
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        logs = state["logs"]
    elif path.exists():
        raise FileExistsError("Existing run, use --resume")
    for epoch in range(len(logs), epochs):
        torch.manual_seed(42 + epoch)
        sampler.set_epoch(epoch)
        stats = []
        for i, rows in enumerate(sampler):
            step = epoch * len(sampler) + i
            optimizer.param_groups[0]["lr"] = schedule(step, meta["steps"])
            loss = train_step(
                model,
                optimizer,
                x[rows],
                ids[rows],
                y[rows],
                teacher,
                step,
                meta["steps"],
                step + 42,
            )
            stats.append(
                [float(loss.total), float(loss.morph), float(loss.phys), loss.alpha]
            )
        entry = {
            "epoch": epoch + 1,
            "loss_morph_phys_alpha": np.mean(stats, axis=0).tolist(),
        }
        print(entry, flush=True)
        logs.append(entry)
        save(
            {
                "meta": meta,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "logs": logs,
            },
            path,
        )
        (DEST / "history.json").write_text(json.dumps(logs, indent=2))
    save({"model": model.encoder.state_dict(), "meta": meta}, DEST / "encoder.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["paper", "official"], default="official")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.epochs, args.batch, args.profile, args.resume)
