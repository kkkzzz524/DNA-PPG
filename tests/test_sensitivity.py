import numpy as np
import pandas as pd

from scripts.sensitivity import groups_for, predict_grid, splits, variants


def test_connected_segments():
    x = np.arange(12).reshape(12, 1)
    x[3] = x[1]
    x[6] = x[4]
    g = groups_for(x)
    assert g[0] == g[1] == g[2] != g[3]


def test_group_isolation():
    g = np.arange(100)
    g[0] = 1
    df = pd.DataFrame({"split": ["train"] * 80 + ["test"] * 20})
    seen = np.zeros(len(g))
    for mode, _, _, a, b in splits(df, g):
        assert not set(g[a]) & set(g[b])
        if mode == "nested":
            seen[b] += 1
    assert np.all(seen == 3)


def test_ridge_heldout_labels_unused():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(30, 8)), rng.normal(size=(30, 3))
    first = predict_grid(x, y, slice(20), slice(20, None))
    y[20:] += 1000
    np.testing.assert_allclose(first, predict_grid(x, y, slice(20), slice(20, None)))


def test_padding():
    x = np.zeros((1, 1250))
    x[0, 493:756] = np.arange(263)
    v = dict(variants(x, np.array([2100])))
    np.testing.assert_array_equal(x[:, 493:756], v["reflect"][:, 493:756])
    assert np.isclose(v["renorm"][0, 493:756].std(), 1)
    assert v["reflect"].shape == x.shape
