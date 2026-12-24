import numpy as np
import pandas as pd
import pytest

from scripts.adapt_eval import match_previous, stats


def test_order_and_prediction_guard():
    df = pd.DataFrame(
        {
            "subject": ["a", "a"],
            "sbp": [120, 115],
            "dbp": [80, 85],
            "delta": [1, 2],
            "direct_sbp": [121, 115],
            "direct_dbp": [83, 82],
        }
    )
    archive = df.rename(columns={"direct_sbp": "pred_sbp", "direct_dbp": "pred_dbp"})
    match_previous(df, archive)
    with pytest.raises(AssertionError):
        match_previous(df, archive.iloc[::-1])
    with pytest.raises(AssertionError):
        match_previous(df, archive.assign(pred_dbp=70))


def test_centered_residual_is_invariant_to_offset():
    df = pd.DataFrame(
        {
            "subject": ["a", "a", "b"],
            "sbp": [120.0, 110.0, 125.0],
            "direct_sbp": [130.0, 125.0, 135.0],
        }
    )
    df["offset_sbp"] = df.direct_sbp - 10
    before = stats(df, "direct", "direct", "sbp")
    after = stats(df, "offset", "direct", "sbp")
    assert before["centered_mae"] == after["centered_mae"]
    assert after["better"] == 2
    assert np.isclose(after["delta_mae"], -10)
