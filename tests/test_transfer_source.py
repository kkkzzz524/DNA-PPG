import numpy as np
import pandas as pd
import pytest

from scripts.transfer_source import fit_fold, inputs, macro_errors, train


def test_wave_shape_and_padding():
    t = np.linspace(0, 10, 1000)
    for x, fs in [(t, 100), (t[:500], 100), (t[:250], 50)]:
        z = inputs(x[None], fs)
        assert z.shape == (1, 1250)
        if len(x) < 1000:
            assert not z[0, :312].any() and not z[0, -313:].any()
    with pytest.raises(ValueError):
        inputs(np.zeros((1, 250)), 50)


def test_equal_subject_weight_and_training_scaler():
    np.testing.assert_allclose(macro_errors([[0], [0], [6]], ["a", "a", "b"]), [3])
    rng = np.random.default_rng(7)
    a = rng.normal(size=(25, 4))
    head, _ = fit_fold(a, a[:, :2], a[:5] + 30, a[:5, :2], np.arange(5))
    np.testing.assert_allclose(head["mean"], a.mean(axis=0))


def test_fold_test_labels_do_not_affect_own_predictions():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "subject": np.arange(20),
            "test_fold": np.arange(20) % 10 + 1,
            "validation_fold": (np.arange(20) + 1) % 10 + 1,
            "sbp": rng.normal(size=20),
            "dbp": rng.normal(size=20),
        }
    )
    z = rng.normal(size=(20, 4))
    first = train(df, z)
    df.loc[df.test_fold == 1, "sbp"] += 100
    second = train(df, z)
    for name, x in first[0].items():
        np.testing.assert_array_equal(x[0], second[0][name][0])
    np.testing.assert_array_equal(
        first[2][df.test_fold == 1], second[2][df.test_fold == 1]
    )
