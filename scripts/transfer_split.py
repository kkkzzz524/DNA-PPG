"""Freeze a local subject split before any source training or target inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TARGETS = ["sbp", "dbp"]
PARTS = ("train", "val", "test")
PROTOCOL = {
    "seed": SEED,
    "max_abs_seconds": 300,
    "level": "10s",
    "holdout_each": 0.15,
    "primary": "center 5s at 50 Hz",
    "controls": ["full 10s", "center 5s within 60s", "center 5s beyond 60s"],
    "input": "resample_poly to 125 Hz, z-score per segment, zero pad to 1250",
    "encoder": "official Dense 512",
    "alpha": [1, 10, 100, 1000, 10000, 100000, 1000000],
    "selection": "per target, minimum subject-balanced validation MAE per source fold",
    "external": "average 10 source fold predictions, no target fitting",
    "bootstrap": 10000,
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(folder, files, **extra):
    dump(
        folder / "lock.json",
        {"files": {name: digest(folder / name) for name in files}, **extra},
    )


def verify(folder):
    meta = read(folder / "lock.json")
    for name, checksum in meta["files"].items():
        require(digest(folder / name) == checksum, f"Modified artifact: {name}")
    return meta


def split_people(people):
    ids = np.random.default_rng(SEED).permutation(sorted(set(people)))
    n = round(len(ids) * PROTOCOL["holdout_each"])
    require(0 < n < len(ids) / 2, "Too few participants")
    return {
        pid: "test" if i < n else "val" if i < 2 * n else "train"
        for i, pid in enumerate(ids)
    }


def classify(df):
    dup = df["wave_hash"].duplicated(keep=False)
    return np.select(
        [df.level != "10s", dup, df.delta.abs() > PROTOCOL["max_abs_seconds"]],
        ["short", "reused", "offset"],
        default="included",
    )


def extract(base, r):
    p = (base / r.json_path).resolve()
    require(p.is_relative_to(base.resolve()), "Invalid path")
    item = read(p)
    require(
        item["trial"]
        and item["pid"] == r.subject
        and item["date_time"] == r.bp_time_bj
        and item["ppg_channel"] == r.matched_channel
        and int(item["abpm_source_row"]) == r.abpm_source_row,
        "Index mismatch",
    )
    require(
        (item["sbp"], item["dbp"]) == (r.sbp, r.dbp)
        and np.isfinite([r.sbp, r.dbp]).all()
        and r.sbp > r.dbp > 0,
        "Invalid BP pair",
    )
    wave = np.asarray(item["ppg"], dtype="<f8")
    w = item["continuous_clean_windows"][0]
    a, b = w["start_sample"], w["end_sample"]
    require(
        w["level"] == r.continuous_clean_level
        and wave.shape == (3000,)
        and 0 <= a < b <= 3000
        and b - a == {"10s": 1000, "5s": 500}[w["level"]]
        and np.isfinite(wave).all()
        and wave[a:b].std() > 1e-8,
        "Invalid clean interval",
    )
    x = wave[a:b]
    delta = (
        pd.Timestamp(r.ppg_start_bj) - pd.Timestamp(r.bp_time_bj)
    ).total_seconds() + (a + b) / 200
    return x, {
        "level": w["level"],
        "delta": delta,
        "start": a,
        "stop": b,
        "wave_hash": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def main(base, root):
    summary = read(base / "summary.json")
    idx = pd.read_csv(base / "samples.csv")
    audit = pd.read_csv(base / "reading_audit.csv")
    keys = ["subject", "abpm_source_row"]
    require(
        len(idx) == summary["matched"]
        and len(audit) == summary["audited"]
        and not audit.duplicated(keys).any()
        and not idx.duplicated(keys).any(),
        "Bad reading manifest",
    )
    fields = keys + ["bp_time_bj", *TARGETS]
    matched = audit[audit.reason == "matched"]
    require(
        len(matched) == len(idx) == len(matched.merge(idx, on=fields)), "Audit mismatch"
    )
    waves, meta = zip(*(extract(base, r) for r in idx.itertuples()), strict=True)
    rows = pd.concat([idx[fields + ["json_path"]], pd.DataFrame(meta)], axis=1)
    rows["decision"] = classify(rows)
    use = rows.decision == "included"
    groups = split_people(rows.loc[use, "subject"])
    rows["split"] = rows.subject.map(groups).fillna("ineligible")
    keep = rows[use].copy()
    require(
        keep.wave_hash.is_unique
        and keep.groupby("subject").split.nunique().eq(1).all(),
        "Wave or subject leakage",
    )
    signals = np.stack([waves[i] for i in keep.index])
    require(
        len(np.unique(signals[:, 250:750], axis=0)) == len(keep), "Repeated central cut"
    )
    manifest = audit[fields + ["reason"]].merge(
        rows.drop(columns=fields[2:]), how="left", on=keys, validate="1:1"
    )
    manifest["decision"] = manifest.decision.fillna(manifest.reason)
    manifest["split"] = manifest.subject.map(groups).fillna("ineligible")
    out = root / "split"
    out.mkdir(parents=True, exist_ok=False)
    manifest.to_csv(out / "audit.csv", index=False)
    keep.to_csv(out / "samples.csv", index=False)
    pd.DataFrame(sorted(groups.items()), columns=["subject", "split"]).to_csv(
        out / "people.csv", index=False
    )
    np.save(out / "signals.npy", signals)
    stats = keep.groupby("split").agg(
        people=("subject", "nunique"), rows=("subject", "size")
    )
    print(stats, manifest.decision.value_counts(), sep="\n")
    lock(
        out,
        ["signals.npy", "people.csv", "samples.csv", "audit.csv"],
        protocol=PROTOCOL,
        counts=stats.to_dict("index"),
        decisions=manifest.decision.value_counts().to_dict(),
        audited=len(audit),
        total=summary["total_labels"],
        matched=len(idx),
        batch_complete=summary["complete"],
        index_hash=digest(base / "samples.csv"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    main(args.batch, args.root)
