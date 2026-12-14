import numpy as np
import pandas as pd
import pytest

from scripts.wrist_data import process, valid_ecsmp
from scripts.wrist_eval import aggregate, binary, splits


def test_fold_subject_disjointness():
    ids = np.repeat(np.arange(15), 5)
    count = np.zeros(len(ids))
    for _, _, a, b in splits(ids):
        assert not set(ids[a]) & set(ids[b])
        count += b
    assert (count == 3).all()


def test_train_only_thresholds():
    x = np.arange(10, dtype=float)
    a = x < 7
    for q in [True, False]:
        y = binary(x, a, q)
        z = binary(np.where(a, x, -100), a, q)
        np.testing.assert_equal(y[a], z[a])


def test_wrist_windows():
    t = np.arange(640) / 64
    x = np.sin(2 * np.pi * 1.2 * t)
    assert valid_ecsmp(x)
    assert not valid_ecsmp(x * 0)
    assert process(x[None]).shape == (1, 1250)
    assert np.all(process(x[None, :512])[:, :125] == 0)
    with pytest.raises(ValueError):
        process(x[None, :128])


def test_period_means_align():
    df = pd.DataFrame(
        {"subject": ["S2", "S1", "S2"], "period": ["b", "a", "b"], "valence": [1, 2, 1]}
    )
    d, x = aggregate("wesad", df, np.array([[1], [9], [5]]))
    assert dict(zip(d.subject, x[:, 0], strict=True)) == {"S1": 9, "S2": 3}
