"""Controlled rerun of the five Table 4 settings on the locked 5B cohort."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dna_ppg.alignment import objective
from dna_ppg.config import load_config
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler, Student
from scripts.train_5b import BATCH, DATA, DEVICE, OUT, SEED, verified_teacher, view
from scripts.train_dna import schedule
from scripts.train_teacher import digest, save, split

DEST = OUT / "ablation"
GROUPS = {
    "S1": (True, False, False),
    "S2": (True, True, False),
    "S3": (False, False, True),
    "S4": (True, False, True),
    "Full": (True, True, True),
}
EPOCHS = 10


def init_hash(net):
    h = hashlib.sha256()
    for k, t in net.state_dict().items():
        h.update(k.encode())
        h.update(t.cpu().numpy().tobytes())
    return h.hexdigest()


def choose(name, losses):
    morph, _, phys = GROUPS[name]
    if morph and phys:
        return losses.total
    return losses.morph if morph else losses.phys


def fit(
    name,
    initial,
    cfg,
    data,
    cache,
    shared,
    *,
    dest=DEST,
    mode="original",
    spo_scale=None,
):
    x, ids, y = data
    morph, soft, phys = GROUPS[name]
    student = Student(cfg).to(DEVICE)
    student.load_state_dict(initial)
    seed = shared["seed"]
    sampler = PairSampler(ids.tolist(), BATCH, seed, official=True)
    n = len(sampler)
    meta = {**shared, "name": name, "init": init_hash(student), "steps": n * EPOCHS}
    if n != 629:
        raise ValueError("Unexpected training set")
    path = dest / name
    path.mkdir(exist_ok=True)
    opt = torch.optim.Adam(student.parameters(), lr=0.001)
    last = path / "last.pt"
    records = []
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["meta"] != meta:
            raise ValueError("Incompatible checkpoint")
        student.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        records = checkpoint["records"]
    for epoch in range(len(records) + 1, EPOCHS + 1):
        torch.manual_seed(seed + epoch)
        rng = np.random.default_rng(seed + epoch)
        sampler.set_epoch(epoch)
        student.train()
        stats = []
        h = hashlib.sha256()
        for i, batch in enumerate(sampler):
            step = (epoch - 1) * n + i
            h.update(np.asarray(batch, dtype="<i8").tobytes())
            raw = x[batch]
            opt.zero_grad(set_to_none=True)
            a = view(raw, rng)
            b = view(raw, rng, (0.2, 0.1, 0.15, 0.25))
            if i == 0:
                for t in (a, b):
                    h.update(t.cpu().numpy().tobytes())
            opt.param_groups[0]["lr"] = schedule(step, n * EPOCHS)
            # Both views update BN in the same order, even for a single objective.
            with torch.set_grad_enabled(morph):
                z = student.encoder(a)[0]
            with torch.set_grad_enabled(phys):
                u = student.encoder(b)[0]
            parts = objective(
                z,
                u,
                ids[batch].to(DEVICE),
                y[batch].to(DEVICE),
                cache[batch] if soft else None,
                cfg,
                step,
                n * EPOCHS,
                mode=mode,
                spo_scale=spo_scale,
            )
            loss = choose(name, parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            stats.append(
                [
                    loss.item(),
                    parts.morph.item(),
                    parts.phys.item(),
                    parts.alpha if morph and phys else float(phys),
                ]
            )
        row = {
            "epoch": epoch,
            "order": h.hexdigest(),
            "loss": np.mean(stats, axis=0).tolist(),
            "steps": len(stats),
        }
        if len(stats) != n:
            raise RuntimeError("Incomplete epoch")
        records.append(row)
        print(name, epoch, row["loss"], flush=True)
        save(
            {
                "meta": meta,
                "model": student.state_dict(),
                "optimizer": opt.state_dict(),
                "records": records,
            },
            last,
        )
        (path / "history.json").write_text(json.dumps(records, indent=2))
    if name == "Full" and dest == DEST:
        old = torch.load(OUT / "encoder.pt", map_location="cpu", weights_only=True)
        delta = max(
            (old["model"][k] - v.cpu()).abs().max().item()
            for k, v in student.encoder.state_dict().items()
        )
        print("Full vs previous", delta, flush=True)
        meta["prior_max_abs"] = delta
    save({"model": student.encoder.state_dict(), "meta": meta}, path / "encoder.pt")


def main(*, fallback=False, mode="original"):
    dest = OUT / "spo_fallback" if fallback else DEST
    if mode != "original":
        dest = OUT / mode
    dest.mkdir(exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    signature = digest(DATA)
    teacher_path = verified_teacher(signature)
    prior = torch.load(OUT / "encoder.pt", map_location="cpu", weights_only=True)[
        "meta"
    ]
    if (
        prior["data"],
        prior["teacher"],
        prior["seed"],
        prior["batch"],
        prior["epochs"],
    ) != (signature, digest(teacher_path), SEED, BATCH, EPOCHS):
        raise RuntimeError("5B mismatch")
    x, tr, _ = split(DATA)
    with np.load(DATA) as d:
        data = (
            x.numpy()[tr],
            torch.from_numpy(d["ids"][tr]),
            torch.from_numpy(d["y"][tr]),
        )
    teacher = load_teacher(teacher_path, DEVICE)
    cfg = load_config(Path("configs/official.yaml"))
    torch.manual_seed(SEED)
    initial = Student(cfg).state_dict()
    save(initial, dest / "initial.pt")
    cache = torch.cat(
        [
            teacher.features(x[rows].to(DEVICE))
            for rows in np.array_split(tr, (len(tr) + 127) // 128)
        ]
    )
    print("Ready", cache.shape, flush=True)
    names = ("Full", "S1", "S2", "S3", "S4")
    scale = None
    if fallback:
        names = ("Full", "S3", "S4")
        scale = training_spo_scale(data[2])
        prior = {**prior, "spo_train_std": scale}
        print("Training SpO2 std", scale, flush=True)
    if mode != "original":
        names = ("Full", "S3", "S4")
        prior = {**prior, "mode": mode}
    for name in names:
        fit(
            name,
            initial,
            cfg,
            data,
            cache,
            prior,
            dest=dest,
            mode=mode,
            spo_scale=scale,
        )


def training_spo_scale(labels):
    values = labels[:, 4].double()
    valid = values[torch.isfinite(values) & (values != -1)]
    if len(valid) < 2 or valid.std(correction=0).item() <= 0:
        raise ValueError("Insufficient training SpO2 variation")
    return valid.std(correction=0).item()


if __name__ == "__main__":
    main()
