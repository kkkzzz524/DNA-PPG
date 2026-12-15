"""Regression checks for stage 8 matched-seed analysis."""

import numpy as np
import pandas as pd
import pytest

from scripts.stage7_stats import analyze
from scripts.stage8_eval import MODELS, PAIRS, SEEDS


def test_epoch_random_streams_are_disjoint():
    streams = [s + epoch for s in SEEDS for epoch in range(1, 11)]
    assert len(set(streams)) == 30


@pytest.mark.parametrize(("task", "expected"), [("SBP", 0.5), ("TMD", 1.0)])
def test_paired_contrasts_use_higher_is_better_gain(task, expected):
    df = pd.DataFrame(
        {
            "seed": np.repeat([42, 43, 44], 20),
            "subject": list(range(20)) * 3,
            "cluster": list(range(20)) * 3,
            "truth": [0, 1] * 30,
            "S3": [0.75, 0.25] * 30,
            "S4": [0.25, 0.75] * 30,
            "Full": 0.5,
        }
    )
    _, effects = analyze("example", task, df, list(MODELS), draws=200, contrasts=PAIRS)
    assert list(zip(effects.new, effects.base, strict=True)) == list(PAIRS)
    assert effects.gain.tolist() == pytest.approx(
        [expected, -expected / 2, expected / 2]
    )
    assert effects.positive_seeds.tolist() == [3, 0, 3]
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(
            "example", task, df[df.seed != 43], list(MODELS), draws=200, contrasts=PAIRS
        )
