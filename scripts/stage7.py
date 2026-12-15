"""Matched cross-dataset evaluation of the 14 frozen 5B checkpoints."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from dna_ppg.models import load_pretrained
from scripts.train_5b import DEVICE, OUT
from scripts.train_teacher import digest
from scripts.wrist_eval import DEST, LOADERS, score

ROOT = Path("outputs/stage7")
FAMILIES = {"": "ablation", "A": "spo_fallback", "B": "stable", "C": "adaptive"}
CONTROLS = {"random": "random", "official": "official", "5C": "5C"}


def checkpoints():
    baseline = None
    order = None
    models = {}
    for prefix, folder in FAMILIES.items():
        directory = OUT / folder
        runs = json.loads((directory / "runs.json").read_text())
        log = pd.read_csv(directory / "training.csv")
        for key in (
            ["S1", "S2", "S3", "S4", "Full"] if not prefix else ["S3", "S4", "Full"]
        ):
            meta = runs[key]
            fields = tuple(
                meta[k]
                for k in ("init", "data", "teacher", "seed", "batch", "steps", "epochs")
            )
            hashes = log[log.model == key].sort_values("epoch").batch_hash.tolist()
            if baseline is None:
                baseline, order = fields, hashes
            if (
                fields != baseline
                or fields[-4:] != (42, 128, 6290, 10)
                or hashes != order
                or len(hashes) != 10
            ):
                raise ValueError("Unmatched training controls")
            path = directory / key / "encoder.pt"
            if digest(path) != meta["sha256"]:
                raise ValueError(f"Checkpoint mismatch {path}")
            models[f"{prefix}-{key}" if prefix else key] = (path, meta["sha256"])
    return models


def check_rows(p, reference):
    cols = ["seed", "fold", "task", "subject", "row", "truth"]
    pd.testing.assert_frame_equal(
        p[cols].reset_index(drop=True),
        reference[cols].reset_index(drop=True),
        check_dtype=False,
    )
    if (
        p.duplicated(["seed", "task", "row"]).any()
        or not np.isfinite(p.prediction).all()
    ):
        raise ValueError("Invalid predictions")
    if p.groupby(["seed", "subject"]).fold.nunique().max() != 1:
        raise ValueError("Participant leakage")


@torch.inference_mode()
def encode(path, sha, signals):
    net = load_pretrained(path, sha256=sha, device=DEVICE)
    return torch.cat(
        [
            net.extract_features(t.to(DEVICE)).cpu()
            for t in torch.from_numpy(signals[:, None]).split(128)
        ]
    ).numpy()


def evaluate(name, models, *, root=ROOT):
    folder = root / name
    folder.mkdir(exist_ok=True, parents=True)
    df, x = LOADERS[name]()
    pd.testing.assert_frame_equal(
        df,
        pd.read_csv(DEST / name / "windows.csv", dtype={"subject": str}),
        check_dtype=False,
    )
    prior = pd.read_csv(DEST / name / "predictions.csv", dtype={"subject": str})
    reference = prior[prior.model == "5B"]
    print(name, len(df), df.subject.nunique(), flush=True)
    for key in sorted(models, key=lambda name: (name != "Full", name)):
        path, sha = models[key]
        dest = folder / f"{key}.csv.gz"
        if dest.exists():
            p = pd.read_csv(dest, dtype={"subject": str})
            if not p.sha.eq(sha).all():
                raise ValueError("Stale checkpoint cache")
        else:
            z = encode(path, sha, x)
            with threadpool_limits(limits=1):
                p = score(name, df, z.astype(float)).assign(sha=sha)
        check_rows(p, reference)
        if key == "Full" and root == ROOT:
            np.testing.assert_allclose(
                p.prediction, reference.prediction, rtol=0, atol=1e-6
            )
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            p.to_csv(tmp, compression="gzip", index=False)
            tmp.replace(dest)
        print(name, key, len(p), flush=True)


if __name__ == "__main__":
    registry = checkpoints()
    for dataset in ("wesad", "ecsmp", "dalia"):
        evaluate(dataset, registry)
