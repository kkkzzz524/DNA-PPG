import numpy as np
import pandas as pd

from scripts.transfer_eval import metrics


def test_repeated_readings_and_paired_difference():
    df = pd.DataFrame(
        {
            "subject": ["a", "a", "b"],
            "sbp": [110.0, 130.0, 115.0],
            "pred_sbp": [120.0, 120.0, 115.0],
            "base_sbp": [120.0, 120.0, 120.0],
        }
    )
    result = metrics(df, "sbp", "pred")
    assert result["macro_mae"] == 5
    assert np.isclose(result["mae"], 20 / 3)
    assert result["subject_mean_mae"] == 0
    assert result["delta_mae"] == -2.5
    assert result["lo"] == 0 and result["hi"] == 10
    assert metrics(df, "sbp", "base")["delta_hi"] == 0
