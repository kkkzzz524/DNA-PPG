"""Evaluate locked wrist heads against archived predictions on exactly the same rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.adapt_fit import extract, frame, models, validate_inputs
from scripts.transfer_eval import metrics
from scripts.transfer_split import TARGETS, digest, lock, require, verify


def match_previous(test, prior):
    require(
        test.subject.tolist() == prior.subject.tolist(), "Participant order mismatch"
    )
    np.testing.assert_allclose(
        test[["delta", *TARGETS]], prior[["delta", *TARGETS]], rtol=0, atol=1e-8
    )
    for t in TARGETS:
        np.testing.assert_allclose(
            test["direct_" + t], prior["pred_" + t], rtol=0, atol=1e-4
        )
        test["direct_" + t] = prior["pred_" + t].to_numpy()


def stats(df, model, ref, t):
    sub = df.subject
    y, p, b = df[t], df[model + "_" + t], df[ref + "_" + t]
    d = pd.DataFrame({"subject": sub, t: y, "pred_" + t: p, "base_" + t: b})
    m = metrics(d, t, "pred")
    diff = ((p - y).abs() - (b - y).abs()).groupby(sub).mean()
    centered = (p - y) - (p - y).groupby(sub).transform("mean")
    return {
        **m,
        "model": model,
        "vs": ref,
        "better": int((diff < 0).sum()),
        "centered_mae": centered.abs().groupby(sub).mean().mean(),
        "reference_within_sd": float((y - y.groupby(sub).transform("mean")).std()),
        "pred_within_sd": float((p - p.groupby(sub).transform("mean")).std()),
    }


def summarize(val, test):
    records = []
    near = test.delta.abs() <= 60
    for name, g in [
        ("validation", val),
        ("test", test),
        ("near", test[near]),
        ("far", test[~near]),
    ]:
        if g.empty:
            continue
        choices = ["direct", "constant", "offset", "adapt"]
        if name == "validation":
            choices += ["flip", "extra", "both"]
        for t in TARGETS:
            for model in choices:
                records.append({"set": name, **stats(g, model, "direct", t)})
            for ref in ("constant", "offset"):
                records.append({"set": name, **stats(g, "adapt", ref, t)})
    return pd.DataFrame(records)


def main(root, out):
    fit = verify(out / "fit")
    rows, sha = validate_inputs(root, out)
    for key, folder in [
        ("source", root),
        ("split", root),
        ("audit", out),
        ("morph", out),
    ]:
        require(fit[key] == digest(folder / key / "lock.json"), "Fit artifact mismatch")
    require(
        fit["encoder"] == sha and fit["code"] == digest(Path("scripts/adapt_fit.py")),
        "Model changed",
    )
    require(
        verify(root / "eval")["source"] == fit["source"], "Previous evaluation mismatch"
    )
    use = rows.split.eq("test")
    test = rows[use].reset_index(drop=True)
    val = pd.read_csv(out / "fit/validation.csv")
    dev = pd.read_csv(out / "fit/index.csv")
    require(
        not set(test.subject) & set(val.subject)
        and not set(test.wave_hash) & set(dev.wave_hash)
        and set(dev.wave_hash) == set(rows.wave_hash[~use]),
        "Test contamination",
    )
    with np.load(out / "fit/head.npz") as head:
        z = extract(root, use, sha)
        predictions = frame(test, models(root, z, head))
    prior = (
        pd.read_csv(root / "eval/predictions.csv")
        .query("variant=='center5'")
        .reset_index(drop=True)
    )
    match_previous(predictions, prior)
    scores = summarize(val, predictions)
    dest = out / "eval"
    dest.mkdir(exist_ok=False)
    predictions.to_csv(dest / "predictions.csv", index=False)
    scores.to_csv(dest / "metrics.csv", index=False)
    lock(
        dest,
        ["metrics.csv", "predictions.csv"],
        fit=digest(out / "fit/lock.json"),
        prior=digest(root / "eval/lock.json"),
        code=digest(Path(__file__)),
    )
    print(
        scores.query("set=='test'")[
            [
                "model",
                "vs",
                "target",
                "macro_mae",
                "lo",
                "hi",
                "delta_mae",
                "delta_lo",
                "delta_hi",
                "better",
                "mae",
                "me",
                "sd",
                "r",
                "centered_mae",
                "pred_within_sd",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
