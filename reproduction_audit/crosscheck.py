"""Cohort intersections, figure metadata, environment and pinned file provenance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.train_teacher import digest

a = Path(__file__).parent
f = pd.read_csv(a / "logs/files.csv")
print(
    "extensions", f.path.str.extract(r"\.([^.]+)$")[0].value_counts().head(25).to_dict()
)
print("TensorBoard events", f.path.str.contains("tfevents").sum())
print("files, bytes", len(f), f.bytes.sum())
for name in ["5b", "5c"]:
    d = np.load("data/" + name + "/vital.npz")
    y = d["y"][:, [1, 3, 4]]
    print(
        name,
        "min median max",
        np.nanpercentile(y, [0, 50, 100], axis=0),
        "screen flags",
        (y > [250, 250, 100]).sum(0),
    )
    if name == "5c":
        h = np.flatnonzero(np.isin(d["ids"], d["held_ids"]))
        print(
            "overlap",
            len(
                set(np.random.default_rng(71).permutation(h)[:2048])
                & set(np.load("outputs/5b/diagnostic_indices.npy"))
            ),
        )
        p = np.load("data/5b/vital.npz")
        for k in ["ids", "start", "y"]:
            np.testing.assert_equal(p[k], d[k][: len(p[k])])
        print("5B prefix OK; wave sample held", d["ids"][52773] in d["held_ids"])
pilot = torch.load(
    "outputs/dna_pilot/encoder.pt", map_location="cpu", weights_only=True
)
print("pilot", pilot["meta"])
for run in ["5b", "5c"]:
    q = Path("outputs") / run
    meta = json.loads((q / "validation.json").read_text())
    assert meta["sha256"] == digest(q / "teacher.pt")
    print(
        run,
        "best teacher epoch",
        torch.load(q / "best.pt", map_location="cpu", weights_only=True)["epoch"],
    )
for k in ["5b", "5c"]:
    p = pd.read_csv(f"outputs/{k}/folds.csv")
    assert p.groupby(["seed", "fold", "group"]).inner.nunique().max() == 1
    assert p[p.inner == -1].groupby(["seed", "group"]).fold.nunique().max() == 1
    assert p.groupby(["seed", "fold", "subject"]).size().eq(1).all()
    print(k, "grouped folds", len(p), p.group.nunique())
for ds in ("dalia", "wesad", "ecsmp"):
    df = pd.read_csv(f"outputs/stage6/{ds}/predictions.csv")
    part = df[df.model == "5C"]
    print(ds, part.groupby(["seed", "task"]).size().to_dict())
    if ds != "dalia":
        print(
            "fold-specific label changes",
            part.groupby(["task", "row"]).truth.nunique().gt(1).sum(),
        )
for path in Path("docs/results").rglob("*.csv"):
    local = Path("outputs") / path.relative_to("docs/results")
    if local.exists():
        print("csv identical", path, path.read_text() == local.read_text())
for folder in ["docs/results", "outputs", str(a / "figures")]:
    pics = []
    for path in Path(folder).rglob("*.png"):
        with Image.open(path) as im:
            pics.append(round(im.info.get("dpi", (0,))[0]))
            im.verify()
    print(folder, len(pics), "PNG dpi", sorted(set(pics)))
