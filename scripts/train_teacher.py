"""Pretrain TF-C independently. Resume at epoch boundaries with fixed-order seeds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dna_ppg.models.tfc import TFC, load_teacher
from dna_ppg.pretraining import augment
from dna_ppg.tfc_loss import teacher_loss
from scripts.prepare_vital import DATA

OUT = Path("outputs/teacher")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def split(path):
    with np.load(path) as d:
        ids = d["ids"]
        unique = np.unique(ids)
        if len(unique) < 4:
            raise ValueError("Need at least four subjects")
        held = np.random.default_rng(42).permutation(unique)[: max(1, len(unique) // 5)]
        if "held_ids" in d:
            held = d["held_ids"]
            if (
                not 0 < len(held) < len(unique)
                or not np.isin(held, unique).all()
                or len(np.unique(held)) != len(held)
            ):
                raise ValueError("Invalid fixed holdout")
        mask = np.isin(ids, held)
        return torch.from_numpy(d["x"]), np.flatnonzero(~mask), np.flatnonzero(mask)


def pair(x, seed):
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)

    def view():
        return torch.stack([augment(s, rng, (0.3, 0.2, 0.3, 0.5), gen) for s in x]).to(
            DEVICE
        )

    return view(), view()


@torch.no_grad()
def validate(net, x, indices, batch):
    net.eval()
    order = np.random.default_rng(2026).permutation(indices)
    result = []
    for i in range(0, len(order) - batch + 1, batch):
        raw = x[order[i : i + batch]]
        a, b = pair(raw, 100000 + i)
        loss = teacher_loss(net, a, b)[0]
        a = raw.to(DEVICE)
        _, t, _, f = net(a, torch.fft.fft(a).abs())
        scores = F.normalize(t) @ F.normalize(f).T
        rank = (scores.argmax(1) == torch.arange(batch, device=DEVICE)).float().mean()
        result.append([loss.item(), rank.item()])
    if not result or not np.isfinite(result).all():
        raise ValueError("Invalid validation batches")
    return np.mean(result, axis=0).tolist()


def run(epochs, batch, resume):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x, train, val = split(DATA)
    if not 2 <= batch <= min(len(train), len(val)):
        raise ValueError("Invalid batch size")
    net = TFC().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    meta = {
        "data": digest(DATA),
        "batch": batch,
        "device": DEVICE,
        "train": len(train),
        "val": len(val),
    }
    path = OUT / "last.pt"
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if meta != state["meta"]:
            raise ValueError("Resume configuration mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
    else:
        if path.exists():
            raise FileExistsError("Use --resume or a fresh output directory")
        loss, acc = validate(net, x, val, batch)
        history = [{"epoch": 0, "val": loss, "recall": acc}]
    for epoch in range(len(history), epochs + 1):
        torch.manual_seed(42 + epoch)
        order = np.random.default_rng(42 + epoch).permutation(train)
        net.train()
        logs = []
        for i in range(0, len(train) - batch + 1, batch):
            a, b = pair(x[order[i : i + batch]], epoch * len(x) + i)
            opt.zero_grad(set_to_none=True)
            losses = teacher_loss(net, a, b)
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            logs.append([v.item() for v in losses])
        loss, acc = validate(net, x, val, batch)
        row = {
            "epoch": epoch,
            "val": loss,
            "recall": acc,
            "train_components": np.mean(logs, axis=0).tolist(),
        }
        print(row, flush=True)
        history.append(row)
        if loss == min(h["val"] for h in history[1:]):
            save(
                {"model": net.state_dict(), "epoch": epoch, "meta": meta},
                OUT / "best.pt",
            )
        save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
                "meta": meta,
            },
            path,
        )
        (OUT / "history.json").write_text(json.dumps(history, indent=2))
    best = load_teacher(OUT / "best.pt", DEVICE)
    loss, acc = validate(best, x, val, batch)
    passed = loss < history[0]["val"] and acc > max(1 / batch, history[0]["recall"])
    summary = {
        **meta,
        "sha256": digest(OUT / "best.pt"),
        "val_loss": loss,
        "recall": acc,
        "passed": passed,
    }
    (OUT / "validation.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.epochs, args.batch, args.resume)
