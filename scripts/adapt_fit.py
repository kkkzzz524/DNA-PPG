"""Train a target-only frozen probe. Polarity/filter variants are validation diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from scripts.transfer_source import FOLDS, features, fit_fold, inputs, predict
from scripts.transfer_split import PROTOCOL, TARGETS, digest, lock, require, verify


def validate_inputs(root, out):
    split = verify(root / "split")
    source = verify(root / "source")
    h = digest(root / "split/lock.json")
    for folder in ("morph", "audit"):
        require(verify(out / folder)["split"] == h, "Audit split changed")
    require(
        verify(out / "morph")["source"] == digest(root / "source/lock.json")
        and source["split"] == h
        and split["protocol"] == source["protocol"] == PROTOCOL,
        "Unexpected inputs",
    )
    for name, key in source["code"].items():
        require(digest(Path("scripts") / name) == key, "Source code changed")
    df = pd.read_csv(root / "split/samples.csv")
    people = pd.read_csv(root / "split/people.csv").set_index(
        "subject", verify_integrity=True
    )
    require(
        df.subject.map(people.split).equals(df.split) and df.wave_hash.is_unique,
        "Identity leakage",
    )
    return df, source["encoder"]


def direct(root, x):
    with np.load(root / "source/heads.npz") as params:
        return np.mean(
            [predict({k: params[k][i - 1] for k in params.files}, x) for i in FOLDS],
            axis=0,
        )


def extract(root, mask, sha):
    signals = np.load(root / "split/signals.npy", mmap_mode="r")
    w = signals[np.asarray(mask), 250:750]
    return features(inputs(w, 100), sha).astype(float)


def fit_development(x, dev):
    require(
        set(dev.split) == {"train", "val"}
        and dev.groupby("subject").split.nunique().eq(1).all(),
        "Expected disjoint development participants",
    )
    tr = dev.split.eq("train").to_numpy()
    y = dev[TARGETS].to_numpy(float)
    head, scores = fit_fold(x[tr], y[tr], x[~tr], y[~tr], dev.subject[~tr])
    return head, pd.DataFrame(
        {"alpha": PROTOCOL["alpha"], "sbp": scores[:, 0], "dbp": scores[:, 1]}
    )


def frame(df, models):
    result = df[["subject", "wave_hash", "delta", *TARGETS]].copy()
    for name, preds in models.items():
        require(
            preds.shape == (len(df), 2) and np.isfinite(preds).all(),
            "Invalid prediction",
        )
        for j, t in enumerate(TARGETS):
            result[name + "_" + t] = preds[:, j]
    return result


def models(root, x, head):
    src = direct(root, x)
    return {
        "direct": src,
        "adapt": predict(head, x),
        "constant": np.tile(head["baseline"], (len(x), 1)),
        "offset": src + head["offset"],
    }


def main(root, out):
    rows, sha = validate_inputs(root, out)
    use = rows.split.isin(["train", "val"])
    dev = rows.loc[use].copy()
    x = extract(root, use, sha)
    tr = dev.split.eq("train").to_numpy()
    with threadpool_limits(limits=2):
        head, scores = fit_development(x, dev)
    head["offset"] = head["baseline"] - direct(root, x[tr]).mean(0)
    predictions = models(root, x[~tr], head)
    # Only the validation cohort sees these alternatives. Never select a transform on test.
    val = dev[~tr]
    signals = np.load(root / "split/signals.npy", mmap_mode="r")[val.index]
    filtered = sosfiltfilt(
        butter(4, [0.5, 8], fs=100, btype="bandpass", output="sos"), signals, axis=1
    )
    for name, w in [("flip", -signals), ("extra", filtered), ("both", -filtered)]:
        z = features(inputs(w[:, 250:750], 100), sha)
        predictions[name] = direct(root, z)
    result = frame(val, predictions)
    dest = out / "fit"
    dest.mkdir(exist_ok=False)
    np.savez(dest / "head.npz", **head)
    np.save(dest / "development.npy", x)
    dev[["wave_hash", "split"]].to_csv(dest / "index.csv", index=False)
    scores.to_csv(dest / "grid.csv", index=False)
    result.to_csv(dest / "validation.csv", index=False)
    lock(
        dest,
        ["head.npz", "development.npy", "index.csv", "grid.csv", "validation.csv"],
        encoder=sha,
        source=digest(root / "source/lock.json"),
        split=digest(root / "split/lock.json"),
        audit=digest(out / "audit/lock.json"),
        morph=digest(out / "morph/lock.json"),
        code=digest(Path(__file__)),
        primary="adapt",
        comparators=["direct", "constant", "offset"],
        seed=PROTOCOL["seed"],
        alpha=head["alpha"].tolist(),
        baseline=head["baseline"].tolist(),
        offset=head["offset"].tolist(),
    )
    print(scores.round(4).to_string(index=False))
    print("alpha", head["alpha"], "offset", head["offset"])
    for name, arr in predictions.items():
        print(
            name,
            np.round(
                pd.DataFrame(abs(arr - val[TARGETS].values))
                .groupby(val.subject.values)
                .mean()
                .mean()
                .values,
                3,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
