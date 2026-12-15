import pandas as pd
import pytest

from scripts.stage7 import check_rows


def test_prediction_matching_and_group_leakage():
    df = pd.DataFrame(
        {
            "seed": [42, 42],
            "fold": [0, 1],
            "task": ["HR", "HR"],
            "subject": ["a", "b"],
            "row": [0, 1],
            "truth": [65, 70],
            "prediction": [67, 75],
        }
    )
    check_rows(df, df)
    with pytest.raises(AssertionError):
        check_rows(df.assign(truth=70), df)
    leaked = df.assign(subject="a")
    with pytest.raises(ValueError, match="leakage"):
        check_rows(leaked, leaked)
    with pytest.raises(ValueError, match="Invalid"):
        check_rows(df.assign(prediction=float("nan")), df)


def test_weighted_auc_matches_sklearn():
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from scripts.stage7_stats import auc_draws

    y = np.array([0, 1, 1, 0, 1])
    score = np.array([0.1, 0.9, 0.1, 0.4, 0.3])
    ids = np.array([0, 0, 1, 2, 1])
    w = np.array([[1, 1, 1], [1, 2, 0], [0, 0, 3]])
    actual = auc_draws(y, score, ids, w)
    for i in (0, 1):
        assert actual[i] == pytest.approx(
            roc_auc_score(y, score, sample_weight=w[i, ids])
        )
    assert np.isnan(actual[2])


def test_positive_gain_means_lower_mae():
    import numpy as np

    from scripts.stage7_stats import PAIRS, analyze

    names = sorted({k for pair in PAIRS for k in pair})
    frame = pd.DataFrame(
        {
            "seed": np.repeat([42, 43, 44], 4),
            "subject": [1, 2, 3, 4] * 3,
            "cluster": [1, 2, 3, 4] * 3,
            "truth": 0.0,
        }
    )
    for i, k in enumerate(names):
        frame[k] = i + frame.subject * 0.1
    _, stats = analyze("dalia", "HR", frame, names, 100)
    for r in stats.itertuples():
        assert r.gain == pytest.approx(names.index(r.base) - names.index(r.new))
