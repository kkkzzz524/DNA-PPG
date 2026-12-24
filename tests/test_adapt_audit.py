import numpy as np
import pytest
from scipy.signal import butter, lfilter

from scripts.adapt_audit import numeric_cell, replay
from scripts.adapt_morph import describe


def test_labels_preserve_values_reject_combined_numbers():
    assert numeric_cell(" 130 ↑") == 130
    with pytest.raises(ValueError):
        numeric_cell("130/70")


def test_export_restores_direction_after_baseline():
    class Dummy:
        def __init__(self, y):
            self.y = y

        def ZhangFit(self):
            return self.y - 1

    x = np.sin(np.arange(3000) * 0.05)
    f = lfilter(*butter(4, [0.25, 10], fs=100, btype="bandpass"), x - x[0])
    assert replay(x, f, f + 1, 1, Dummy) == (0.0, 0.0)
    assert replay(x, f, f + 1, 0, Dummy)[1] > 1


def test_inversion_maintains_spectral_power():
    z = np.random.default_rng(8).normal(size=(25, 250))
    a, b = describe(z), describe(-z)
    assert np.isclose(a["slope"], -b["slope"])
    assert np.isclose(a["high_power"], b["high_power"])
