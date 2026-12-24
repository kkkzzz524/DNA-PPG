"""Descriptive direction and passband checks. No label-dependent tuning."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram, resample_poly
from scipy.stats import skew

from scripts.transfer_source import load_source
from scripts.transfer_split import digest, lock, require, verify


def describe(waves):
    x = np.asarray(waves, float)
    require(
        x.ndim == 2 and x.shape[1] == 250 and np.isfinite(x).all(),
        "Expected 5 s at 50 Hz",
    )
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    f, p = periodogram(x, fs=50, window="hann", axis=1)
    dx = np.diff(x, axis=1)
    tilt = skew(x, axis=1)
    slope = np.log(np.maximum(dx.max(1), 1e-8) / np.maximum(-dx.min(1), 1e-8))
    return {
        "skew": float(np.median(tilt)),
        "positive_skew": float((tilt > 0).mean()),
        "slope": float(np.median(slope)),
        "positive_slope": float((slope > 0).mean()),
        "high_power": float(np.median(p[:, f > 5].sum(1) / p[:, f > 0].sum(1))),
    }


def main(data, root, out):
    meta = verify(root / "source")
    verify(root / "split")
    require(
        meta["assignment"] == digest(data / "fold_assignments.csv"), "Source changed"
    )
    table, x = load_source(data)
    order = pd.read_csv(root / "source/oof.csv", dtype={"subject": str})
    require(table.wave_hash.equals(order.wave_hash), "Source order or wave mismatch")
    rows = pd.read_csv(root / "split/samples.csv")
    w = np.load(root / "split/signals.npy")[rows.split.eq("train"), 250:750]
    z = resample_poly(w, 1, 2, axis=1)
    res = pd.DataFrame(
        [
            {"domain": name, "n": len(v), **describe(v)}
            for name, v in [("Aurora", x), ("train", z), ("negative", -z)]
        ]
    )
    dest = out / "morph"
    dest.mkdir(parents=True, exist_ok=False)
    res.to_csv(dest / "stats.csv", index=False)
    lock(
        dest,
        ["stats.csv"],
        source=digest(root / "source/lock.json"),
        split=digest(root / "split/lock.json"),
    )
    print(res.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "root", "out"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
