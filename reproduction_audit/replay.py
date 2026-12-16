"""Replay wrist labels/features and paired OOF head predictions, without training encoders."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from scripts.stage7 import check_rows, encode
from scripts.train_5b import DEVICE
from scripts.train_teacher import digest
from scripts.wrist_data import RAW, ArrayReader, process
from scripts.wrist_eval import DEST, LOADERS, score


def main():
    path = Path("outputs/5c/encoder.pt")
    for name in ["wesad", "ecsmp", "dalia"]:
        t = time.perf_counter()
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        base = DEST / name
        df = pd.read_csv(base / "windows.csv", dtype={"subject": str})
        cache = np.load(base / "5C.npy", mmap_mode="r")
        if name == "dalia":
            with (RAW / "dalia/S1.pkl").open("rb") as f:
                raw = ArrayReader(f, encoding="latin1").load()
            x = np.asarray(raw["signal"]["wrist"]["BVP"]).ravel()
            windows = np.lib.stride_tricks.sliding_window_view(x, 512)[::128]
            np.testing.assert_allclose(
                df[df.subject == "S1"].HR, np.ravel(raw["label"])
            )
            samples = process(windows[:128])
        else:
            metadata, samples = LOADERS[name]()
            pd.testing.assert_frame_equal(df, metadata, check_dtype=False)
        z = encode(path, digest(path), samples)
        diff = np.max(np.abs(z - cache[: len(z)]))
        print(name, samples.shape, z.shape, "max feature error", diff)
        print("feature tolerance 1e-5", diff < 1e-5)
        if name != "dalia":
            prior = (
                pd.read_csv(base / "predictions.csv", dtype={"subject": str})
                .query("model=='5C'")
                .reset_index(drop=True)
            )
            with threadpool_limits(limits=1):
                p = score(name, df, z.astype(float))
                original = score(name, df, cache.astype(float))
            print(
                "cache probability error",
                abs(prior.prediction - original.prediction).max(),
            )
            check_rows(p, prior)
            err = abs(prior.prediction - p.prediction).max()
            print("OOF probabilities", len(p), "max error", err)
            print("probability tolerance 1e-5", err < 1e-5)
        print(
            "seconds",
            time.perf_counter() - t,
            "peak allocated MiB",
            torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None,
        )


if __name__ == "__main__":
    main()
