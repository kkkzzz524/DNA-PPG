"""Paper-profile student on 5C. Defaults to three isolated schedule checks."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dna_ppg.alignment import phys_target, training_scales
from dna_ppg.config import load_config
from dna_ppg.models import load_pretrained
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler, Student
from scripts.expand_vital import DEST, EXPANDED
from scripts.train_5b import DEVICE, verified_teacher
from scripts.train_teacher import digest, save, split

OUT = Path("outputs/stage9")
CONFIG = Path("configs/paper.yaml")


def learning_rate(step, total):
    """Use both endpoints and an integer number of warmup steps."""
    if not 0 <= step < total or total < 3:
        raise ValueError("Invalid schedule position")
    warm = max(1, round(total * 0.05))
    if step <= warm:
        return 0.001 * step / warm
    return 0.0005 * (1 + np.cos(np.pi * (step - warm) / (total - 1 - warm))).item()


def check_pairs(subjects):
    if (
        len(subjects) % 2
        or not torch.equal(subjects[::2], subjects[1::2])
        or len(subjects.unique()) != len(subjects) // 2
    ):
        raise ValueError("Expected exactly two windows per subject")


def restore(path, meta, model, opt):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["meta"] != meta:
        raise ValueError(
            "Checkpoint does not match cohort, teacher, configuration or code"
        )
    records = ck["records"]
    steps = {int(v["step"]) for v in ck["optimizer"]["state"].values()}
    if (
        steps != {len(records)}
        or not records
        or len(records) % meta["batches"]
        or records[-1]["step"] != len(records) - 1
    ):
        raise ValueError("Incomplete epoch")
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["optimizer"])
    return records


def run(*, train=False, resume=False, fallback=False, seed=42):
    if resume and not train:
        raise ValueError("Only training runs can resume")
    cfg = load_config(CONFIG)
    if cfg.profile != "paper" or cfg.batch_size != 256 or cfg.epochs != 10:
        raise ValueError("Expected the 10-epoch 256-sample paper profile")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sha = digest(EXPANDED)
    teacher_path = verified_teacher(sha, DEST)
    x, tr, held = split(EXPANDED)
    with np.load(EXPANDED) as data:
        ids = torch.from_numpy(data["ids"])
        y = torch.from_numpy(data["y"])
    if (
        np.intersect1d(ids[tr], ids[held]).size
        or len(ids[tr].unique()) < cfg.batch_size // 2
    ):
        raise ValueError("Incompatible participant split")
    sampler = PairSampler(ids[tr].tolist(), cfg.batch_size, seed, official=False)
    n = len(sampler)
    total = cfg.epochs * n
    scales = training_scales(y[tr]) if fallback else None
    meta = {
        "profile": cfg.model_dump(),
        "data": sha,
        "teacher": digest(teacher_path),
        "train": len(tr),
        "held": len(held),
        "train_subjects": int(ids[tr].unique().numel()),
        "batches": n,
        "total": total,
        "seed": seed,
        "mode": "normalized",
        "fallback": scales.tolist() if scales is not None else None,
        "code": {
            str(p): digest(p)
            for p in [
                Path("scripts/stage9_paper.py"),
                *sorted(Path("src/dna_ppg").rglob("*.py")),
            ]
        },
        "torch": str(torch.__version__),
        "device": DEVICE,
    }
    teacher = load_teacher(teacher_path, DEVICE)
    torch.manual_seed(seed)
    model = Student(cfg).to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    dest = OUT / ("fallback" if fallback else "paper") / str(seed)
    last = dest / "last.pt"
    history = []
    if train:
        if resume:
            history = restore(last, meta, model, opt)
            if len(history) > total:
                raise ValueError("Too many updates")
        else:
            dest.mkdir(parents=True, exist_ok=False)

    def update(batch, step, probe=False):
        rows = tr[batch]
        group = ids[rows]
        check_pairs(group)
        if len(np.unique(rows)) != cfg.batch_size:
            raise ValueError("Repeated signal index")
        lr = learning_rate(step, total)
        torch.manual_seed(seed * 100000 + step)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        labels = y[rows].to(DEVICE)
        if probe:
            target = phys_target(labels, cfg, mode="normalized", mad_fallback=scales)
            torch.testing.assert_close(
                target.sum(1), torch.ones(len(rows), device=DEVICE), rtol=0, atol=1e-6
            )
            if target.diag().any() or not torch.isfinite(target).all():
                raise ValueError("Invalid physiological target")
        loss = model(
            x[rows],
            group,
            labels,
            teacher,
            step,
            total,
            seed * 100000 + step,
            mode="normalized",
            mad_fallback=scales,
        )
        if not torch.isfinite(loss.total):
            raise FloatingPointError("Invalid loss")
        loss.total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        )
        if probe:
            if any(p.grad is not None for p in teacher.parameters()):
                raise AssertionError("Teacher received gradients")
            if (
                not model.head[0].weight.grad.norm() > 0
                or not model.encoder.first_block_conv.conv.weight.grad.norm() > 0
            ):
                raise AssertionError("Projection or backbone gradient is missing")
        opt.step()
        row = {
            "step": step,
            "lr": lr,
            "alpha": loss.alpha,
            "loss": loss.total.item(),
            "morph": loss.morph.item(),
            "phys": loss.phys.item(),
            "grad_norm": norm.item(),
            "batch_digest": hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20
            if DEVICE == "cuda"
            else None,
        }
        if probe:
            row.update(
                subjects=len(group.unique()),
                max_mass_error=(target.sum(1) - 1).abs().max().item(),
                peak_gt_099=int((target.max(1).values > 0.99).sum()),
            )
        return row

    if not train:
        # Work on a fresh student and Adam state at each selected position.
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for step in (0, total // 2, total - 1):
            model.load_state_dict(initial)
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            sampler.set_epoch(step // n + 1)
            batch = next(islice(iter(sampler), step % n, None))
            history.append(update(batch, step, True))
        kind = "fallback" if fallback else "paper"
        OUT.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp) / "encoder.pt"
            save({"model": model.encoder.state_dict()}, path)
            frozen = load_pretrained(path, sha256=digest(path))
            with torch.no_grad():
                features = frozen.extract_features(x[held[:4]])
                if features.shape != (4, 512) or not torch.isfinite(features).all():
                    raise ValueError("Unexpected export")
        report = {
            "kind": "isolated step checks, no trained model",
            "meta": meta,
            "records": history,
        }
        (OUT / f"smoke_{kind}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(kind, n, total, history)
        return
    for epoch in range(len(history) // n + 1, cfg.epochs + 1):
        sampler.set_epoch(epoch)
        for i, batch in enumerate(sampler):
            history.append(update(batch, (epoch - 1) * n + i))
        if len(history) != epoch * n:
            raise RuntimeError("Incomplete epoch")
        save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "records": history,
                "meta": meta,
            },
            last,
        )
        (dest / "history.json").write_text(json.dumps(history, allow_nan=False))
        print(epoch, history[-1], flush=True)
    if len(history) == total and not (dest / "encoder.pt").exists():
        save({"model": model.encoder.state_dict(), "meta": meta}, dest / "encoder.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run all ten epochs instead of smoke checks",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Use training-only SD when MAD degenerates",
    )
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
