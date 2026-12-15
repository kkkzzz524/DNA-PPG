"""Verify matched pretraining, then reuse the exact stage 7 downstream protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from dna_ppg.config import load_config
from dna_ppg.pretraining import Student
from scripts.ablate_5b import DEST, init_hash
from scripts.evaluate_5b import probe
from scripts.ppgbp import prepare
from scripts.score_ablation import audit_training, extract
from scripts.sensitivity import groups_for, variants
from scripts.stage7 import ROOT as BASE
from scripts.stage7 import check_rows, evaluate
from scripts.stage7_stats import analyze, read
from scripts.stage8_train import MODELS, ROOT, SEEDS, directory
from scripts.train_teacher import digest

PAIRS = (("S4", "S3"), ("Full", "S4"), ("Full", "S3"))
TASKS = {
    "ppgbp": ("SBP", "DBP", "HR"),
    "dalia": ("HR",),
    "wesad": ("valence", "arousal"),
    "ecsmp": ("TMD",),
}
REFERENCE = Path("docs/results/stage7")


def verify(seed):
    folder = directory(seed)
    baseline = json.loads((DEST / "runs.json").read_text())
    known = json.loads((REFERENCE / "audit.json").read_text())["sha256"]
    info = baseline if seed == 42 else audit_training(folder, MODELS)
    torch.manual_seed(seed)
    expected = init_hash(Student(load_config(Path("configs/official.yaml"))))
    for name in MODELS:
        row = info[name]
        if any(
            row[k] != baseline[name][k]
            for k in ("teacher", "data", "batch", "steps", "epochs", "train", "held")
        ) or (row["seed"], row["init"], row["sha256"]) != (
            seed,
            expected,
            digest(folder / name / "encoder.pt"),
        ):
            raise ValueError(f"Training mismatch {seed} {name}")
        if seed == 42 and row["sha256"] != known[name]:
            raise ValueError("Stage 7 checkpoint changed")
    return {name: info[name] for name in MODELS}


def predict(seed, info):
    folder = directory(seed)
    df, signals, lengths = prepare()
    groups = groups_for(*dict(variants(signals, lengths)).values())
    features = extract(info, signals, folder)
    p = probe(df, groups, features, output=folder)
    pd.testing.assert_frame_equal(read(folder / "folds.csv"), read(DEST / "folds.csv"))
    p.to_csv(folder / "predictions.csv", index=False)
    models = {
        name: (folder / name / "encoder.pt", row["sha256"])
        for name, row in info.items()
    }
    for dataset in ("wesad", "ecsmp", "dalia"):
        evaluate(dataset, models, root=folder)


def paired_rows(seed, dataset, info):
    folder = directory(seed)
    if dataset == "ppgbp":
        ref = read(DEST / "predictions.csv").rename(columns={"target": "task"})
        table = read(folder / "predictions.csv").rename(columns={"target": "task"})
        base = ref[ref.model == "Full"].copy()
        base["row"] = base.subject
        if table.groupby(["seed", "group"]).fold.nunique().max() != 1:
            raise ValueError("Duplicate waveform leakage")
    else:
        base = read(BASE / dataset / "Full.csv.gz")
    wide = base[["subject", "seed", "row", "task", "fold", "truth"]].reset_index(
        drop=True
    )
    wide["cluster"] = base["group" if dataset == "ppgbp" else "subject"].to_numpy()
    for name in MODELS:
        if dataset == "ppgbp":
            p = table[table.model == name].copy()
            p["row"] = p.subject
            np.testing.assert_array_equal(p.group, base.group)
        else:
            cache = BASE if seed == 42 else folder
            p = read(cache / dataset / f"{name}.csv.gz")
            if not p.sha.eq(info[name]["sha256"]).all():
                raise ValueError("Stale encoder cache")
        check_rows(p, base)
        wide[name] = p.prediction.to_numpy()
    return wide


def run(seed):
    info = verify(seed)
    if seed != 42:
        predict(seed, info)
    out = ROOT / str(seed)
    out.mkdir(exist_ok=True, parents=True)
    summaries, effects = [], []
    for dataset, tasks in TASKS.items():
        wide = paired_rows(seed, dataset, info)
        if set(wide.task) != set(tasks):
            raise ValueError("Missing task")
        for task in tasks:
            scores, stats = analyze(
                dataset, task, wide[wide.task == task], list(MODELS), contrasts=PAIRS
            )
            summaries.append(scores.assign(pretrain=seed))
            effects.append(stats.assign(pretrain=seed))
    summary = pd.concat(summaries, ignore_index=True)
    if seed == 42:
        old = read(REFERENCE / "summary.csv")
        keys = ["dataset", "task", "model"]
        cols = ["seed42", "seed43", "seed44", "mean", "sd"]
        pd.testing.assert_frame_equal(
            summary.set_index(keys).sort_index()[cols],
            old[old.model.isin(MODELS)].set_index(keys).sort_index()[cols],
            rtol=0,
            atol=1e-10,
        )
    summary.to_csv(out / "metrics.csv", index=False)
    pd.concat(effects).to_csv(out / "effects.csv", index=False)
    (out / "verified.json").write_text(json.dumps(info, indent=2))
    print(
        seed,
        summary.pivot(index=["dataset", "task"], columns="model", values="mean").round(
            4
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for seed in [args.seed] if args.seed else SEEDS:
            run(seed)
