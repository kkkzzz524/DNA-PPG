"""Replay locked waveform processing and check source Excel rows without changing them."""

import argparse
import hashlib
import re
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from openpyxl import load_workbook
from scipy.signal import butter, lfilter

from scripts.transfer_split import digest, lock, read, require, verify


def numeric_cell(value):
    m = re.fullmatch(r"(\d+)(?:\.0+)?[^\d.]*", re.sub(r"\s+", "", str(value)))
    require(m is not None, "Unrecognized BP cell")
    return int(m[1])


def check_excel(batch, raw, person, rows):
    folder = batch / "labels" / person
    sig = read(folder / "source.json")
    require(
        sig["subject"] == person and digest(folder / "labels.csv") == sig["sha256"],
        "Label digest",
    )
    books = [
        p for p in (raw / person).rglob("*.xlsx") if digest(p) == sig["book_sha256"]
    ]
    require(len(books) == 1, "Workbook digest")
    wb = load_workbook(books[0], read_only=True, data_only=True, keep_links=False)
    try:
        cells = list(wb.active.values)
    finally:
        wb.close()
    labels = pd.read_csv(folder / "labels.csv").set_index(
        "source_row", verify_integrity=True
    )
    for r in rows.itertuples():
        i = r.abpm_source_row
        layout = [s for s in sig["layouts"] if s.get("from_row", s.get("header")) <= i][
            -1
        ]
        time, s, d = [cells[i - 1][c - 1] for c in layout["columns"][1:4]]
        lab = labels.loc[i]
        require(
            pd.Timestamp(time)
            == pd.Timestamp(r.bp_time_bj)
            == pd.Timestamp(lab.measurement_time_local)
            and numeric_cell(s) == r.sbp == lab.sbp
            and numeric_cell(d) == r.dbp == lab.dbp
            and lab.valid == 1
            and lab.subject_key == person,
            "ABPM mismatch",
        )


def replay(raw, filtered, corrected, inv, baseline):
    sign = -1 if inv else 1
    f = lfilter(*butter(4, [0.25, 10], fs=100, btype="bandpass"), raw - raw[0])
    fb = sign * baseline(sign * filtered).ZhangFit()
    return float(np.max(abs(f - filtered)) / filtered.std()), float(
        np.max(abs(fb - corrected)) / corrected.std()
    )


def audit_person(batch, raw, person, rows, library):
    baseline = runpy.run_path(str(library))["BaselineRemoval"]
    check_excel(batch, raw, person, rows)
    pair = batch / "pairs" / person
    best = pd.read_csv(pair / "joint_best_match.csv").set_index(
        "abpm_source_row", verify_integrity=True
    )
    candidates = pd.read_csv(
        pair / "abpm_ppg_candidate_ranking_continuous10s5s.csv",
        usecols=[
            "abpm_source_row",
            "candidate_rank",
            "processed_file",
            "selected_for_bp",
        ],
    )
    first = candidates[candidates.candidate_rank == 1].set_index(
        "abpm_source_row", verify_integrity=True
    )
    records = []
    for r in rows.itertuples():
        j = best.loc[r.abpm_source_row]
        c = first.loc[r.abpm_source_row]
        require(
            c.selected_for_bp
            and c.processed_file == j.processed_file
            and j.continuous_clean_level == "10s",
            "Candidate rank",
        )
        item = read(batch / r.json_path)
        beat = read(Path(j.beats_file))
        win = item["continuous_clean_windows"][0]
        require(
            item["pid"] == beat["subject"] == person
            and item["ppg_channel"] == beat["channel"] == j.matched_channel
            and beat["window_id"] == j.window_id
            and item["abpm_source_row"] == r.abpm_source_row
            and (item["sbp"], item["dbp"], item["date_time"])
            == (r.sbp, r.dbp, r.bp_time_bj)
            and (win["start_sample"], win["end_sample"]) == (r.start, r.stop),
            "PPG metadata",
        )
        u = pd.read_csv(
            j.processed_file,
            usecols=[
                "raw_ppg",
                "f_ppg",
                "fb_ppg",
                "used_invert",
                "smart_invert_used",
                "timestamp_ms",
            ],
        )
        inv = int(beat["used_invert"])
        require(
            len(u) == 3000
            and inv in (0, 1)
            and u.used_invert.eq(inv).all()
            and u.smart_invert_used.eq(inv).all()
            and beat["fs"] == 100,
            "Window flags",
        )
        ticks = u.timestamp_ms.to_numpy()
        first_time = pd.Timestamp(ticks[0], unit="ms") + pd.Timedelta(hours=8)
        require(
            first_time
            == pd.Timestamp(j.ppg_start_bj)
            == pd.Timestamp(item["ppg_start_time"])
            and np.all(np.diff(ticks) > 0),
            "Start or ordering",
        )
        center = (r.start + r.stop) // 2
        delta = (first_time - pd.Timestamp(r.bp_time_bj)).total_seconds() + (
            ticks[center] - ticks[0]
        ) / 1000
        require(
            abs(delta - r.delta) < 0.001 and abs(delta) <= 300, "Window center mismatch"
        )
        a, b, y = [u[k].to_numpy(float) for k in ("raw_ppg", "f_ppg", "fb_ppg")]
        ef, eb = replay(a, b, y, inv, baseline)
        z = np.array(item["ppg"], dtype="<f8")
        np.testing.assert_allclose(z, (y - y.mean()) / y.std(), atol=2e-6, rtol=2e-6)
        require(
            hashlib.sha256(z[r.start : r.stop].tobytes()).hexdigest() == r.wave_hash,
            "Cut mismatch",
        )
        records.append(
            {
                "idx": r.Index,
                "invert": inv,
                "band_error": ef,
                "baseline_error": eb,
                "delta": delta,
                "tick_error_ms": float(
                    np.max(abs(ticks - ticks[0] - np.arange(3000) * 10))
                ),
            }
        )
    return records


def main(batch, raw, root, out):
    plan = verify(root / "split")
    require(digest(batch / "samples.csv") == plan["index_hash"], "Wrong batch")
    rows = pd.read_csv(root / "split/samples.csv")
    library = batch.parents[1] / "runtime/vp/Lib/site-packages/BaselineRemoval.py"
    jobs = (
        delayed(audit_person)(batch, raw, person, group, library)
        for person, group in rows.groupby("subject")
    )
    data = Parallel(n_jobs=4)(jobs)
    df = (
        pd.DataFrame([s for group in data for s in group]).set_index("idx").sort_index()
    )
    require(
        df.index.equals(rows.index) and np.isfinite(df.values).all(), "Missing rows"
    )
    x = np.load(root / "split/signals.npy")
    require(
        len(x) == len(rows)
        and all(
            hashlib.sha256(v.tobytes()).hexdigest() == h
            for v, h in zip(x, rows.wave_hash, strict=True)
        ),
        "Frozen sample mismatch",
    )
    print(df.agg(["min", "median", "max"]).to_string(), df.invert.sum())
    require(
        df.band_error.max() < 1e-3 and df.baseline_error.max() < 1e-4,
        "Filter replay mismatch",
    )
    dest = out / "audit"
    dest.mkdir(parents=True, exist_ok=False)
    df.to_csv(dest / "replay.csv")
    lock(
        dest,
        ["replay.csv"],
        split=digest(root / "split/lock.json"),
        baseline=digest(library),
        windows=len(rows),
        subjects=rows.subject.nunique(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("batch", "raw", "root", "out"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
