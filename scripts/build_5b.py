"""Bounded VitalDB acquisition with per-case restart and deterministic order."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.prepare_vital import windows
from scripts.vital_pilot import RAW, TRACKS, fetch

BASE = Path("data/5b")
DATA = BASE / "vital.npz"


def process(row):
    dest = BASE / f"{row['caseid']}.npz"
    if dest.exists():
        return dest
    try:
        for t in TRACKS:
            fetch((row[t], RAW / f"{row[t]}.csv"))
        wave = pd.read_csv(RAW / f"{row[TRACKS[0]]}.csv")
        if (
            wave.Time.iloc[0] != 0
            or wave.Time.iloc[1] != 0.002
            or abs(wave.Time.iloc[-1] - len(wave) / 500) > 0.1
        ):
            raise ValueError("Invalid timing")
        nums = []
        for key in TRACKS[1:]:
            t, x = pd.read_csv(RAW / f"{row[key]}.csv").to_numpy().T
            good = np.isfinite(x) & (x > 0)
            nums.append((t[good], x[good]))
        samples = []
        for start, x in windows(wave.iloc[:, 1].to_numpy()):
            vals = []
            for t, v in nums:
                part = v[(t >= start) & (t < start + 10)]
                vals.append(part.mean() if part.size else np.nan)
            m, h, s = vals
            if np.isfinite(h) or np.isfinite(s):
                samples.append((start, x, [np.nan, m, np.nan, h, s]))
        if not samples:
            raise ValueError("Empty")
        starts, waves, y = map(np.array, zip(*samples, strict=True))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            ids=np.full(len(y), int(row["subjectid"])),
            start=starts,
            x=waves[:, None].astype("float32"),
            y=y.astype("float32"),
        )
        tmp.replace(dest)
        return dest
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        print(row["caseid"], str(e)[:90], flush=True)
        return None


def main():
    BASE.mkdir(exist_ok=True, parents=True)
    tracks = pd.read_csv(RAW / "vital_tracks.csv")
    table = (
        tracks[tracks.tname.isin(TRACKS)]
        .pivot(index="caseid", columns="tname", values="tid")
        .dropna()
    )
    cases = pd.read_csv(
        RAW / "vital_cases.csv", usecols=["caseid", "subjectid", "caseend"]
    )
    chosen = (
        cases.query("8000<caseend<13500")
        .join(table, on="caseid", how="inner")
        .drop_duplicates("subjectid")
        .sample(frac=1, random_state=42)
        .head(140)
    )
    chosen.to_csv(BASE / "manifest.csv", index=False)
    paths = []
    total = 0
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(chosen), 5):
            for path in pool.map(process, chosen.iloc[i : i + 5].to_dict("records")):
                if path:
                    with np.load(path) as d:
                        total += len(d["ids"])
                    paths.append(path)
                if total >= 100000:
                    break
            print(len(paths), total, flush=True)
            if total >= 100000:
                break
    if total < 99000:
        raise ValueError("Insufficient usable cases")
    result = {}
    for k in ("ids", "start", "x", "y"):
        chunks = []
        for path in paths:
            with np.load(path) as data:
                chunks.append(data[k])
        result[k] = np.concatenate(chunks)
    print(result["x"].shape, np.isfinite(result["y"]).sum(0))
    np.savez(DATA, **result)


if __name__ == "__main__":
    main()
