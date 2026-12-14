"""Build 64 Hz wrist cohorts using the pinned upstream annotation files."""

import pickle
import runpy
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import butter, cheby2, filtfilt, find_peaks, resample_poly

from scripts.fetch_wrist import RAW
from scripts.ppgbp import ROOT

REFERENCE = ROOT / "reference/DNA-PPG/downstream"
DEST = ROOT / "outputs/stage6"


def process(waves):
    x = np.asarray(waves, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (512, 640) or not np.isfinite(x).all():
        raise ValueError("Expected finite 8 s or 10 s BVP windows")
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(min=1e-8)
    b, a = cheby2(4, 20, [0.5, 12], btype="bandpass", fs=64)
    z = resample_poly(filtfilt(b, a, x), 125, 64, axis=1)
    pad = (1250 - z.shape[1]) // 2
    return np.pad(z, ((0, 0), (pad, pad))).astype("float32")


def wesad():
    meta = runpy.run_path(str(REFERENCE / "wesad_info.py"))["wesad_all_info"]
    rows = []
    waves = []
    for uid, periods in meta.items():
        with (
            zipfile.ZipFile(RAW / "wesad" / f"{uid}_E4_Data.zip") as archive,
            archive.open("BVP.csv") as stream,
        ):
            x = pd.read_csv(stream, header=None, skiprows=1).iloc[:, 0].to_numpy()
        if x[0] != 64:
            raise ValueError("Unexpected WESAD frequency")
        for name, period in periods.items():
            start = period["start_idx"] + 30 * 64
            end = period["end_idx"] - 30 * 64
            for left in range(start, end - 60 * 64 + 1, 60 * 64):
                wave = x[left + 25 * 64 : left + 35 * 64]
                if len(wave) != 640:
                    raise ValueError("Incomplete WESAD window")
                waves.append(wave)
                rows.append((uid, name, period["valence"], period["arousal"]))
    return pd.DataFrame(
        rows, columns=["subject", "period", "valence", "arousal"]
    ), process(waves)


def valid_ecsmp(x):
    if not np.isfinite(x).all() or x.std() < 1e-4 or np.isclose(x, x[0]).mean() > 0.95:
        return False
    a, b, c, d = np.percentile(x, [1, 25, 75, 99])
    if c - b < 1e-6 or (d - a) / (c - b) > 20:
        return False
    num, den = butter(3, [0.5, 8], btype="bandpass", fs=64)
    peaks = find_peaks(filtfilt(num, den, x), distance=19)[0]
    return 40 <= 6 * len(peaks) <= 180


def ecsmp():
    meta = runpy.run_path(str(REFERENCE / "ecsmp_info.py"))
    rows = []
    waves = []
    for uid in meta["e4_ids"]:
        label = meta["tmd_data"].get(uid)
        if pd.isna(label):
            continue
        col = (
            pd.read_csv(RAW / "ecsmp" / f"{uid}.csv", header=None, skiprows=1)
            .iloc[:, 0]
            .to_numpy()
        )
        if col[0] != 64:
            raise ValueError("Unexpected ECSMP frequency")
        x = col[1 + 600 * 64 : -600 * 64]
        hour = 3600 * 64
        for start in range(0, len(x) - hour + 1, hour):
            for offset in np.linspace(0, hour - 640, 5, dtype=int):
                wave = x[start + offset : start + offset + 640]
                if valid_ecsmp(wave):
                    rows.append((uid, label))
                    waves.append(wave)
    return pd.DataFrame(rows, columns=["subject", "TMD"]), process(waves)


class ArrayReader(pickle.Unpickler):
    """Restrict the publisher's legacy scientific format to NumPy primitives."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected type {module}.{name}")
        return allowed[module, name]


def dalia():
    rows = []
    waves = []
    for i in range(1, 16):
        uid = f"S{i}"
        with (RAW / "dalia" / f"{uid}.pkl").open("rb") as f:
            data = ArrayReader(f, encoding="latin1").load()
        x = np.asarray(data["signal"]["wrist"]["BVP"]).ravel()
        y = np.asarray(data["label"]).ravel()
        windows = np.lib.stride_tricks.sliding_window_view(x, 512)[::128]
        if len(windows) != len(y) or not np.isfinite(y).all():
            raise ValueError(f"Alignment mismatch {uid}: {len(windows)}, {len(y)}")
        rows.extend((uid, float(v)) for v in y)
        for j in range(0, len(y), 512):
            waves.append(process(windows[j : j + 512]))
    return pd.DataFrame(rows, columns=["subject", "HR"]), np.concatenate(waves)
