import numpy as np
import pandas as pd
import pytest

from scripts.ppgbp import folds, partition, preprocess


def test_preprocess():
    for n in [2100, 4200]:
        y = preprocess(np.sin(np.arange(n) * 0.01))
        assert y.shape == (1250,) and np.isfinite(y).all() and y.std() > 0
        assert y[0] == y[-1] == 0
    with pytest.raises(ValueError):
        preprocess(np.zeros(2100))


def test_partition():
    ids = np.arange(219)
    result = partition(ids)
    assert [(result == x).sum() for x in ["train", "val", "test"]] == [131, 44, 44]
    np.testing.assert_array_equal(result, partition(ids))
    with pytest.raises(ValueError):
        partition(np.zeros(219))


def test_duplicate_guard():
    df = pd.DataFrame({"split": ["train"] * 4 + ["val", "test"]})
    signals = np.arange(18).reshape(-1, 1)
    signals[12] = signals[0]
    fold = folds(df, signals)
    assert fold[0] == fold[4] and fold[5] == -1
    signals[15] = signals[1]
    with pytest.raises(ValueError, match="boundary"):
        folds(df, signals)
