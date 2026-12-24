import numpy as np
import pandas as pd
import pytest

from scripts.adapt_fit import fit_development


def test_no_test_group_or_shared_identity():
    df = pd.DataFrame({"split": ["train", "val", "test"], "subject": ["a", "b", "c"]})
    x = np.zeros((3, 2))
    with pytest.raises(ValueError):
        fit_development(x, df)
    df.loc[2] = ["val", "a"]
    with pytest.raises(ValueError):
        fit_development(x, df)


def test_validation_does_not_enter_scaler_or_training_mean():
    x = np.random.default_rng(27).normal(size=(24, 5))
    x[-4:] += 25
    df = pd.DataFrame(
        {
            "split": ["train"] * 20 + ["val"] * 4,
            "subject": range(24),
            "sbp": x[:, 0],
            "dbp": x[:, 1],
        }
    )
    h, g = fit_development(x, df)
    np.testing.assert_allclose(h["mean"], x[:20].mean(0))
    np.testing.assert_allclose(h["baseline"], x[:20, :2].mean(0))
    for j, t in enumerate(["sbp", "dbp"]):
        assert h["alpha"][j] == g.loc[g[t].idxmin(), "alpha"]
