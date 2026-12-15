"""Audit overlapping windows and compare errors with equal participant weights."""

import numpy as np
import pandas as pd

from scripts.wrist_data import DEST

MODELS = ["random", "official", "5B", "5C"]


def audit(frame, windows):
    keys = ["model", "seed", "row"]
    if (
        frame.duplicated(keys).any()
        or set(frame.model) != set(MODELS)
        or set(frame.seed) != {42, 43, 44}
    ):
        raise ValueError("Unexpected model, seed or duplicate row")
    if (
        len(frame) != len(windows) * 12
        or windows.subject.nunique() != 15
        or not np.isfinite(frame.prediction).all()
    ):
        raise ValueError("Incomplete predictions")
    if frame.groupby(["seed", "subject"]).fold.nunique().max() != 1:
        raise ValueError("Participant crossed folds")
    if frame.groupby("seed").fold.nunique().min() != 5:
        raise ValueError("Missing fold")
    rows = windows.iloc[frame.row.to_numpy()]
    if not np.array_equal(rows.subject, frame.subject) or not np.allclose(
        rows.HR, frame.truth, atol=1e-9, rtol=0
    ):
        raise ValueError("Window alignment mismatch")
    frame = frame.assign(error=(frame.prediction - frame.truth).abs())
    person = frame.groupby(["subject", "model"]).error.mean().unstack()[MODELS]
    rng = np.random.default_rng(414)
    indices = rng.integers(0, len(person), (10000, len(person)))
    results = []
    for name in MODELS:
        values = person[name].to_numpy()
        delta = values - person["5B"].to_numpy()
        lo, hi = np.quantile(delta[indices].mean(1), [0.025, 0.975])
        results.append(
            [
                name,
                frame.loc[frame.model == name, "error"].mean(),
                values.mean(),
                delta.mean(),
                lo,
                hi,
            ]
        )
    return pd.DataFrame(
        results,
        columns=[
            "model",
            "window_mae",
            "participant_mae",
            "delta_vs_5B",
            "low",
            "high",
        ],
    )


def main():
    root = DEST / "dalia"
    result = audit(
        pd.read_csv(root / "predictions.csv"), pd.read_csv(root / "windows.csv")
    )
    original = pd.read_csv(root / "summary.csv").set_index("model").loc[MODELS]
    np.testing.assert_allclose(result.window_mae, original["mean"], atol=1e-9, rtol=0)
    result.to_csv(root / "participant_summary.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
