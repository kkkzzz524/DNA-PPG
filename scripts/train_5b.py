"""Stage 5B: independent teacher, BN calibration, then frozen-teacher student."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicSpline
from torch import nn

from dna_ppg.alignment import objective
from dna_ppg.config import load_config
from dna_ppg.models.tfc import TFC, load_teacher
from dna_ppg.pretraining import PairSampler, Student
from dna_ppg.tfc_loss import teacher_loss
from scripts.build_5b import DATA
from scripts.train_dna import schedule
from scripts.train_teacher import DEVICE, digest, save, split, validate

OUT = Path("outputs/5b")
BATCH = 128
SEED = 42


def view(raw, rng, probs=(0.30, 0.20, 0.30, 0.50)):
    """Vectorized version of the four active waveform transformations."""
    x = raw.copy()
    noise, warp, scale, crop = rng.random((4, len(x))) < np.array(probs)[:, None]
    x[noise] += rng.normal(0, 0.05, x[noise].shape)
    n = x.shape[-1]
    if warp.any():
        t = np.arange(n)
        knots = np.linspace(0, n - 1, 6)
        speeds = CubicSpline(knots, rng.normal(1, 0.2, (6, warp.sum())))(t)
        clocks = np.cumsum(speeds, axis=0)
        for i, clock in zip(np.flatnonzero(warp), clocks.T, strict=True):
            x[i, 0] = np.interp(t, clock / clock[-1] * (n - 1), x[i, 0])
    x[scale] *= rng.normal(1, 0.1, (scale.sum(), 1, 1))
    for i in np.flatnonzero(crop):
        u = rng.beta(0.5, 0.5)
        length = round(n * max(u, 1 - u))
        if length < n:
            start = rng.integers(n - length)
            x[i, :, :start] = 0
            x[i, :, start + length :] = 0
    return torch.from_numpy(x).to(DEVICE)


def verified_teacher(data_hash, out=None):
    if out is None:
        out = OUT
    meta = json.loads((out / "validation.json").read_text())
    path = out / "teacher.pt"
    if (
        not meta["passed"]
        or digest(path) != meta["sha256"]
        or data_hash != meta["data"]
    ):
        raise RuntimeError("Teacher identity or quality check failed")
    return path


@torch.no_grad()
def calibrate(x, tr, val, history, data_hash, out=OUT):
    path = out / "best.pt"
    net = load_teacher(path, DEVICE)
    original = validate(net, x, val, BATCH)
    for layer in net.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    order = np.random.default_rng(SEED).permutation(tr)
    for i in range(0, len(tr) - BATCH + 1, BATCH):
        a = x[order[i : i + BATCH]].to(DEVICE)
        net(a, torch.fft.fft(a).abs())
    loss, acc = validate(net, x, val, BATCH)
    dest = out / "teacher.pt"
    save({"model": net.state_dict(), "source": digest(path), "data": data_hash}, dest)
    report = {
        "data": data_hash,
        "sha256": digest(dest),
        "original": original,
        "loss": loss,
        "recall": acc,
        "passed": loss < history[0]["val"]
        and acc > max(history[0]["recall"], 1 / BATCH),
    }
    print(report, flush=True)
    (out / "validation.json").write_text(json.dumps(report, indent=2))


def run(stage, epochs, resume, *, data=DATA, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    teacher_stage = stage == "tfc"
    signature = digest(data)
    x, tr, va = split(data)
    with np.load(data) as d:
        ids = torch.from_numpy(d["ids"])
        y = torch.from_numpy(d["y"])
        pd.DataFrame(
            {
                "subject": ids.numpy(),
                "start": d["start"],
                "validation": np.isin(np.arange(len(x)), va),
            }
        ).to_csv(out / "manifest.csv", index=False)
    val = np.random.default_rng(71).permutation(va)[:2048]
    cfg = load_config(Path("configs/official.yaml"))
    if teacher_stage:
        model = TFC().to(DEVICE)
        n = len(tr) // BATCH
    else:
        teacher = load_teacher(verified_teacher(signature, out), DEVICE)
        torch.manual_seed(SEED)
        model = Student(cfg).to(DEVICE)
        sampler = PairSampler(ids[tr].tolist(), BATCH, SEED, official=True)
        n = len(sampler)
        # Cache the frozen, unaugmented teacher output only for training rows.
        cache = torch.cat(
            [
                teacher.features(x[rows].to(DEVICE))
                for rows in np.array_split(tr, (len(tr) + 127) // 128)
            ]
        )
    meta = {
        "stage": stage,
        "data": signature,
        "batch": BATCH,
        "steps_per_epoch": n,
        "train": len(tr),
        "held": len(va),
        "teacher": None if teacher_stage else digest(out / "teacher.pt"),
        "epochs": epochs,
        "seed": SEED,
    }
    print(meta, flush=True)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0001 if teacher_stage else 0.001
    )
    last = out / f"{stage}_last.pt"
    history = []
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("Configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
    elif last.exists():
        raise FileExistsError("Use --resume")
    elif teacher_stage:
        loss, acc = validate(model, x, val, BATCH)
        history.append({"epoch": 0, "val": loss, "recall": acc})
    for epoch in range(history[-1]["epoch"] + 1 if history else 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        if teacher_stage:
            batches = rng.permutation(len(tr))[: n * BATCH].reshape(n, BATCH)
        else:
            sampler.set_epoch(epoch)
            batches = iter(sampler)
        logs = []
        for i, batch in enumerate(batches):
            step = (epoch - 1) * n + i
            raw = x.numpy()[tr[batch]]
            optimizer.zero_grad(set_to_none=True)
            a = view(raw, rng)
            if teacher_stage:
                parts = teacher_loss(model, a, view(raw, rng))
            else:
                optimizer.param_groups[0]["lr"] = schedule(step, n * epochs)
                b = view(raw, rng, (0.2, 0.1, 0.15, 0.25))
                parts = objective(
                    model.encoder(a)[0],
                    model.encoder(b)[0],
                    ids[tr[batch]].to(DEVICE),
                    y[tr[batch]].to(DEVICE),
                    cache[batch],
                    cfg,
                    step,
                    n * epochs,
                )
            parts[0].backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), float("inf"), error_if_nonfinite=True
            )
            optimizer.step()
            logs.append([float(v.detach()) if torch.is_tensor(v) else v for v in parts])
            if (i + 1) % 100 == 0:
                print(
                    stage,
                    epoch,
                    i + 1,
                    round(float(np.mean(logs, axis=0)[0]), 4),
                    flush=True,
                )
        row = {"epoch": epoch, "components": np.mean(logs, axis=0).tolist()}
        if teacher_stage:
            row["val"], row["recall"] = validate(model, x, val, BATCH)
            if epoch == 1 or row["val"] < min(h["val"] for h in history[1:]):
                save(
                    {"model": model.state_dict(), "epoch": epoch, "meta": meta},
                    out / "best.pt",
                )
        print(row, flush=True)
        history.append(row)
        save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "meta": meta,
            },
            last,
        )
        (out / f"{stage}.json").write_text(json.dumps(history, indent=2))
    if teacher_stage:
        calibrate(x, tr, val, history, signature, out)
    else:
        save({"model": model.encoder.state_dict(), "meta": meta}, out / "encoder.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tfc", "dna"])
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    run(args.stage, args.epochs, args.resume)
