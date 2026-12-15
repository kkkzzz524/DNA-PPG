"""Repeat 5B student pretraining with independent random streams and a fixed teacher."""

import json
from pathlib import Path

import numpy as np
import torch

from dna_ppg.config import load_config
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import Student
from scripts.ablate_5b import DEST, fit, init_hash
from scripts.train_5b import DATA, DEVICE, verified_teacher
from scripts.train_teacher import digest, save, split

ROOT = Path("outputs/stage8")
SEEDS = (42, 142, 242)
MODELS = ("S3", "S4", "Full")


def directory(seed):
    return DEST if seed == 42 else ROOT / str(seed)


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    teacher_path = verified_teacher(digest(DATA))
    prior = json.loads((DEST / "runs.json").read_text())["S3"]
    if (
        prior["data"],
        prior["teacher"],
        prior["seed"],
        prior["batch"],
        prior["epochs"],
    ) != (digest(DATA), digest(teacher_path), 42, 128, 10):
        raise ValueError("5B reference changed")
    shared = {
        k: v for k, v in prior.items() if k not in {"name", "init", "sha256", "steps"}
    }
    x, tr, held = split(DATA)
    if (len(tr), len(held)) != (80625, 19843):
        raise ValueError("Unexpected cohort")
    with np.load(DATA) as d:
        data = (
            x.numpy()[tr],
            torch.from_numpy(d["ids"][tr]),
            torch.from_numpy(d["y"][tr]),
        )
    teacher = load_teacher(teacher_path, DEVICE)
    cfg = load_config(Path("configs/official.yaml"))
    with torch.no_grad():
        cache = torch.cat(
            [
                teacher.features(x[rows].to(DEVICE))
                for rows in np.array_split(tr, (len(tr) + 127) // 128)
            ]
        )
    for seed in SEEDS:
        torch.manual_seed(seed)
        student = Student(cfg)
        initial = student.state_dict()
        if seed == 42:
            if init_hash(student) != prior["init"]:
                raise ValueError("Baseline initialization changed")
            continue
        dest = directory(seed)
        dest.mkdir(parents=True, exist_ok=True)
        save(initial, dest / "initial.pt")
        for name in MODELS:
            print("Student", seed, name, DEVICE, flush=True)
            if (dest / name / "encoder.pt").exists():
                continue
            fit(name, initial, cfg, data, cache, {**shared, "seed": seed}, dest=dest)


if __name__ == "__main__":
    main()
