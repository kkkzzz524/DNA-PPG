"""Fetch a bounded public VitalDB subset; no downstream data."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
BASE = "https://api.vitaldb.net/"
TRACKS = ["SNUADC/PLETH", "Solar8000/ART_MBP", "Solar8000/HR", "Solar8000/PLETH_SPO2"]


def fetch(item):
    tid, path = item
    if not path.exists() or not path.stat().st_size:
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl.exe",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "150",
                "--retry",
                "2",
                BASE + tid,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        import gzip

        payload = tmp.read_bytes()
        if payload.startswith(b"\x1f\x8b"):
            tmp.write_bytes(gzip.decompress(payload))
        if not tmp.read_bytes().startswith((b"Time,", b"caseid,")):
            raise ValueError("Unexpected track response")
        tmp.replace(path)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for key, tid in [("tracks", "trks"), ("cases", "cases")]:
        fetch((tid, RAW / f"vital_{key}.csv"))
    tracks = pd.read_csv(RAW / "vital_tracks.csv")
    cases = pd.read_csv(
        RAW / "vital_cases.csv", usecols=["caseid", "subjectid", "caseend"]
    )
    table = (
        tracks[tracks.tname.isin(TRACKS)]
        .pivot(index="caseid", columns="tname", values="tid")
        .dropna()
    )
    selected = (
        cases.query("2400 < caseend < 4100")
        .join(table, on="caseid", how="inner")
        .drop_duplicates("subjectid")
        .sort_values("caseid")
        .head(12)
    )
    print(selected.caseid.tolist(), flush=True)
    selected.to_csv(RAW / "pilot.csv", index=False)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                fetch,
                [
                    (row[t], RAW / f"{row[t]}.csv")
                    for _, row in selected.iterrows()
                    for t in TRACKS
                ],
            )
        )


if __name__ == "__main__":
    main()
