"""Build the local offline report without exporting participant identifiers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build() -> Path:
    results = ROOT / "docs/results/stage7"
    scores = pd.read_csv(results / "summary.csv")
    effects = pd.read_csv(results / "effects.csv")
    for table, keys, count in [
        (scores, ["model"], 17),
        (effects, ["new", "base"], 15),
    ]:
        sizes = table.groupby(["dataset", "task"]).size()
        if (
            len(sizes) != 7
            or not sizes.eq(count).all()
            or table.duplicated(["dataset", "task", *keys]).any()
        ):
            raise ValueError("Incomplete or duplicated stage 7 results")

    indices = np.load(ROOT / "outputs/5b/diagnostic_indices.npy")
    with np.load(ROOT / "data/5b/vital.npz") as vital:
        ids = vital["ids"][indices]
        pair = indices[[0, np.flatnonzero(ids != ids[0])[0]]]
        waves = vital["x"][pair, 0].astype(float).round(5)
    if waves.shape != (2, 1250):
        raise ValueError("Expected two 10-second VitalDB windows")

    predictions = pd.read_csv(ROOT / "outputs/5c/predictions.csv")
    points = {}
    for task in ("SBP", "DBP", "HR"):
        rows = predictions.loc[predictions.target == task].groupby("subject")
        if len(rows) != 219 or not rows.size().eq(3).all():
            raise ValueError(f"Unexpected prediction coverage for {task}")
        points[task] = rows[["truth", "prediction"]].mean().round(3).values.tolist()

    repeats = pd.read_csv(ROOT / "docs/results/stage8/metrics.csv")
    pairs = pd.read_csv(ROOT / "docs/results/stage8/contrasts.csv")
    if (
        len(repeats) != 63
        or len(pairs) != 21
        or repeats.duplicated(["dataset", "task", "model", "pretrain"]).any()
        or pairs.duplicated(["dataset", "task", "new", "base"]).any()
    ):
        raise ValueError("Incomplete or duplicated stage 8 results")

    payload = json.dumps(
        {
            "scores": scores.drop(columns="person_mae").to_dict("records"),
            "effects": effects.to_dict("records"),
            "repeats": repeats.drop(columns="person_mae").to_dict("records"),
            "pairs": pairs.to_dict("records"),
            "waves": waves.tolist(),
            "points": points,
        },
        allow_nan=False,
    ).replace("<", "\\u003c")
    template = (ROOT / "docs/progress.template.html").read_text(encoding="utf-8-sig")
    if template.count("__DATA__") != 1:
        raise ValueError("Missing or duplicate report placeholder")
    dest = ROOT.parent / "output/DNA-PPG-progress.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    return dest


if __name__ == "__main__":
    print(build())
