"""Real cohort, optimizer and evaluation artifacts. Never write to training folders."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import cheby2, filtfilt, resample_poly, sosfiltfilt

from dna_ppg.alignment import phys_target, weight
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler
from scripts.check_alignment import OFF
from scripts.prepare_vital import windows
from scripts.train_dna import schedule
from scripts.train_teacher import digest
from scripts.vital_pilot import RAW, TRACKS

A = Path(__file__).parent
T = A / "tables"


def save(fig, k):
    for ext in ["png", "svg"]:
        fig.savefig(A / "figures" / f"{k}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def raw_check(x, ids, t, y):
    rng = np.random.default_rng(20261216)
    k = rng.integers(len(x))
    f = pd.read_csv("data/5b/manifest.csv")
    case = f[f.subjectid == ids[k]].iloc[0]
    data = pd.read_csv(RAW / (case[TRACKS[0]] + ".csv"))
    w = data.iloc[:, 1].to_numpy()
    seconds = data.Time.to_numpy()
    anchors = np.flatnonzero(np.isfinite(seconds))
    drift = np.abs(seconds[anchors] - anchors / 500)
    start = round(t[k] * 500)
    bounds = np.flatnonzero(np.diff(np.r_[False, np.isfinite(w), False])).reshape(-1, 2)
    i, j = next((a, b) for a, b in bounds if a <= start < b)
    v = resample_poly(w[i:j], 1, 4)
    bp = sosfiltfilt(
        cheby2(4, 20, [0.5, 12], fs=125, btype="bandpass", output="sos"), v
    )
    sm = filtfilt(np.ones(6) / 6, [1.0], bp)
    offset = (start - i) // 4
    sl = slice(offset, offset + 1250)
    z = (sm[sl] - sm[sl].mean()) / sm[sl].std()
    check = next(
        row for time, row in windows(w[i:j]) if abs(time + i / 500 - t[k]) < 1e-5
    )
    np.testing.assert_array_equal(check.astype("f"), x[k])
    np.testing.assert_allclose(z, x[k], atol=1e-6)
    vals = []
    for key in TRACKS[1:]:
        stamps, m = pd.read_csv(RAW / (case[key] + ".csv")).to_numpy().T
        part = m[(stamps >= t[k]) & (stamps < t[k] + 10) & np.isfinite(m) & (m > 0)]
        vals.append(np.mean(part) if len(part) else np.nan)
    np.testing.assert_allclose(vals, y[k, [1, 3, 4]], equal_nan=True, rtol=1e-6)
    print(
        "raw sample index, max error, valid labels, time anchors and max drift s",
        k,
        abs(z - x[k]).max(),
        np.isfinite(vals).sum(),
        len(anchors),
        drift.max(),
    )
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, title, items in zip(
        axs.flat,
        [
            "Raw PPG",
            "Resampling detail",
            "Bandpass and smoothing",
            "Stored standardized PPG",
        ],
        [
            [("500 Hz", w[start : start + 5000], 500)],
            [("500 Hz", w[start : start + 500], 500), ("125 Hz", v[sl][:125], 125)],
            [
                ("125 Hz input", v[sl] - v[sl].mean(), 125),
                ("0.5-12 Hz", bp[sl], 125),
                ("Smoothed", sm[sl], 125),
            ],
            [("Z-score", x[k], 125)],
        ],
        strict=True,
    ):
        for label, arr, fs in items:
            ax.plot(
                np.arange(len(arr)) / fs,
                arr,
                label=label,
                lw=1.1,
                ls="--" if label == "125 Hz" else "-",
            )
        ax.set(
            title=title,
            xlabel="Time (s)",
            ylabel="Z-score" if ax is axs[1, 1] else "Amplitude (a.u.)",
        )
        ax.legend(fontsize=8)
    fig.suptitle(
        "VitalDB  |  One randomly selected 5B training-cohort window (filter input centered for display)"
    )
    save(fig, "wave")


def scan():
    torch.set_num_threads(1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    records = []
    training = []
    curves, plots = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for run in ["5b", "5c"]:
        dpath = Path("data") / run / "vital.npz"
        folder = Path("outputs") / run
        with np.load(dpath) as d:
            x = d["x"][:, 0]
            y = d["y"]
            ids = d["ids"]
            t = d["start"]
            held = (
                d["held_ids"]
                if run == "5c"
                else np.random.default_rng(42).permutation(np.unique(ids))[:19]
            )
        tr = np.flatnonzero(~np.isin(ids, held))
        idx = np.lexsort((t, ids))
        delta = np.diff(t[idx])[np.diff(ids[idx]) == 0]
        unique = len({hashlib.blake2b(row, digest_size=16).digest() for row in x})
        assert np.isfinite(x).all() and len(set(ids[tr]) & set(held)) == 0
        if run == "5b":
            raw_check(x, ids, t, y)
            initial = hashlib.sha256(x).digest()
            num = len(x)
        else:
            assert hashlib.sha256(x[:num]).digest() == initial
        valid = np.isfinite(y) & (y != -1)
        stats = dict(
            run=run,
            bytes=dpath.stat().st_size,
            n=len(x),
            unique=unique,
            subjects=len(np.unique(ids)),
            train=len(tr),
            held=len(ids) - len(tr),
            train_ids=len(set(ids[tr])),
            min_dt=delta.min(),
            overlap=int((delta < 9.999999).sum()),
            max_z_mean=abs(x.mean(1)).max(),
            max_sd_err=abs(x.std(1) - 1).max(),
            max_abs=np.abs(x).max(),
            both_missing=int((~valid[:, 3:].any(1)).sum()),
            out_of_range=int(
                ((y[:, 4] > 100) | (y[:, 3] > 250) | (y[:, 1] > 250)).sum()
            ),
            **dict(
                zip(["DBP", "MBP", "SBP", "HR", "SpO2"], (~valid).sum(0), strict=True)
            ),
        )
        sampler = PairSampler(ids[tr].tolist(), 128, 42, official=True)
        sampler.set_epoch(1)
        zero = multi = flat = masslow = 0
        labs = torch.tensor(y[tr])
        for batch in sampler:
            ll = labs[batch]
            si = ids[tr[batch]]
            multi += int(((si[:, None] == si).sum(1) > 2).sum())
            q = phys_target(ll, OFF)
            mass = q.sum(1)
            zero += int((mass == 0).sum())
            masslow += int((mass < 0.99).sum())
            spo = ll[:, 4]
            flat += int((spo - spo.nanmedian()).abs().nanmedian() == 0)
        stats.update(
            epoch1_rows=len(sampler) * 128,
            multi_positive=multi,
            zero_mass_cpu=zero,
            mass_lt_099=masslow,
            zero_spo_mad=flat,
        )
        print(stats, flush=True)
        records.append(stats)
        for ax, c, unit in zip(
            axes[0], [1, 3, 4], ["MBP (mmHg)", "HR (bpm)", "SpO2 (%)"], strict=True
        ):
            ax.hist(y[valid[:, c], c], bins=45, histtype="step", label=run.upper())
            ax.set(xlabel=unit, ylabel="Windows", title="Observed " + unit.split()[0])
        axes[1, 0].bar(
            np.arange(5) + (0.18 if run == "5c" else -0.18),
            100 * (~valid).mean(0),
            width=0.36,
            label=run.upper(),
        )
        axes[1, 0].set(
            xticks=np.arange(5),
            xticklabels=["DBP", "MBP", "SBP", "HR", "SpO2"],
            ylabel="Missing (%)",
            title="Missing labels",
        )
        for ax, values, title in zip(
            axes[1, 1:],
            [[len(tr), len(ids) - len(tr)], [len(set(ids[tr])), len(held)]],
            ["Windows", "Subjects"],
            strict=True,
        ):
            ax.bar(
                np.arange(2) + (0.18 if run == "5c" else -0.18),
                values,
                width=0.36,
                label=run.upper(),
            )
            ax.set(
                xticks=[0, 1],
                xticklabels=["Train", "Held out"],
                ylabel="Count",
                title=title,
            )

        def load(p, base=folder):
            return torch.load(base / p, map_location="cpu", weights_only=True)

        enc = load("encoder.pt")
        sha = digest(dpath)
        teacher = load("teacher.pt")
        load_teacher(folder / "teacher.pt")
        assert (
            teacher["source"] == digest(folder / "best.pt") and teacher["data"] == sha
        )
        assert enc["meta"]["teacher"] == digest(folder / "teacher.pt")
        for stage in ["tfc", "dna"]:
            state = load(stage + "_last.pt")
            h = json.loads((folder / (stage + ".json")).read_text())
            assert h == state["history"] and state["meta"]["data"] == sha
            steps = {int(s["step"]) for s in state["optimizer"]["state"].values()}
            n = state["meta"]["steps_per_epoch"]
            assert steps == {n * h[-1]["epoch"]} and state["meta"]["batch"] == 128
            vals = np.array([k["components"] for k in h if k["epoch"]])
            assert np.isfinite(vals).all()
            final = state["optimizer"]["param_groups"][0]["lr"]
            item = {
                "run": run,
                "stage": stage,
                "epochs": h[-1]["epoch"],
                "updates": max(steps),
                "last_lr": final,
                "first_loss": vals[0, 0],
                "last_loss": vals[-1, 0],
                "sha256": digest(folder / (stage + "_last.pt")),
            }
            if stage == "dna":
                assert enc["meta"] == state["meta"] and all(
                    torch.equal(v, state["model"]["encoder." + k])
                    for k, v in enc["model"].items()
                )
                calc = (
                    np.array([weight(i, n * 10, OFF) for i in range(10 * n)])
                    .reshape(10, n)
                    .mean(1)
                )
                item["alpha_err"] = max(abs(calc - vals[:, 3]))
                assert item["alpha_err"] < 1e-10 and final == schedule(
                    n * 10 - 1, n * 10
                )
                for col, (ax, title) in enumerate(
                    zip(
                        plots.flat,
                        [
                            "Joint loss",
                            "Morph-SSL loss",
                            "Phys-Align loss",
                            "Phys-Align weight",
                        ],
                        strict=True,
                    )
                ):
                    ax.plot(np.arange(1, 11), vals[:, col], "o-", label=run.upper())
                    ax.set(xlabel="Epoch", ylabel="Epoch mean", title=title)
            training.append(item)
            print(item)
    for ax in [*axes.flat, *plots.flat]:
        ax.legend(fontsize=8)
    fig.suptitle("VitalDB cohorts  |  5C includes 5B")
    curves.suptitle("DNA-PPG student  |  Logged epoch averages")
    save(fig, "cohort")
    save(curves, "training")
    pd.DataFrame(records).to_csv(T / "cohort.csv", index=False)
    pd.DataFrame(training).to_csv(T / "training.csv", index=False)


if __name__ == "__main__":
    scan()
