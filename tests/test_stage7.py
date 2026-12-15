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
