"""Build nonoverlapping windows from continuous finite VitalDB runs."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import cheby2, filtfilt, resample_poly, sosfiltfilt

from scripts.vital_pilot import RAW, TRACKS

DATA = Path("data/vital_pilot.npz")


def windows(x):
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(x), False])).reshape(-1, 2)
    sos = cheby2(4, 20, [0.5, 12], btype="bandpass", fs=125, output="sos")
    for start, end in edges:
        size = (end - start) // 5000
        if not size:
            continue
        v = resample_poly(x[start:end], 1, 4)
        y = filtfilt(np.ones(6) / 6, [1.0], sosfiltfilt(sos, v))
        for i in range(size):
            a = v[i * 1250 : (i + 1) * 1250]
            b = y[i * 1250 : (i + 1) * 1250]
            span = np.ptp(np.percentile(a, [5, 95]))
            if (
                span < 1e-6
                or b.std() < 1e-6
                or np.mean(abs(np.diff(a)) < 0.01 * span) > 0.95
            ):
                continue
            yield start / 500 + i * 10, (b - b.mean()) / b.std()


def main():
    rows = []
    for _, case in pd.read_csv(RAW / "pilot.csv").iterrows():
        df = pd.read_csv(RAW / f"{case[TRACKS[0]]}.csv")
        if (
            df.Time.iloc[0] != 0
            or df.Time.iloc[1] != 0.002
            or abs(df.Time.iloc[-1] - len(df) / 500) > 0.1
        ):
            raise ValueError("Unexpected PPG timing")
        nums = []
        for key in TRACKS[1:]:
            t, x = pd.read_csv(RAW / f"{case[key]}.csv").to_numpy().T
            good = np.isfinite(x) & (x > 0)
            nums.append((t[good], x[good]))
        for start, wave in windows(df.iloc[:, 1].to_numpy()):
            labels = []
            for t, x in nums:
                part = x[(t >= start) & (t < start + 10)]
                labels.append(part.mean() if part.size else np.nan)
            mbp, hr, spo = labels
            if np.isfinite(hr) or np.isfinite(spo):
                rows.append(
                    (int(case.subjectid), start, wave, [np.nan, mbp, np.nan, hr, spo])
                )
    ids, starts, waves, y = map(np.array, zip(*rows, strict=True))
    print(np.unique(ids, return_counts=True)[1], len(ids), np.isfinite(y).sum(0))
    if not np.isfinite(waves).all() or len(np.unique(ids)) != 12:
        raise ValueError("Incomplete subset")
    np.savez(
        DATA,
        ids=ids,
        start=starts,
        x=waves[:, None].astype("float32"),
        y=y.astype("float32"),
    )


if __name__ == "__main__":
    main()
