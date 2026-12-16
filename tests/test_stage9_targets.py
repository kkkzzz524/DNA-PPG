from pathlib import Path

import pytest
import torch

from dna_ppg.alignment import phys_target, training_scales
from dna_ppg.config import load_config


@pytest.mark.parametrize("profile", ["paper", "official"])
def test_normalized_agrees_on_regular_batch(profile):
    cfg = load_config(Path(f"configs/{profile}.yaml"))
    y = torch.arange(35, dtype=torch.float64).reshape(7, 5)
    y[0, 1] = float("nan")
    y[3, 4] = -1
    y[6, 4] = float("inf")
    expected = phys_target(y, cfg)
    for fallback in [None, training_scales(y)]:
        p = phys_target(y, cfg, mode="normalized", mad_fallback=fallback)
        torch.testing.assert_close(p, expected, atol=1e-9, rtol=0)
        assert not p.diag().any()


def test_normalized_restores_low_mass_and_zero_rows():
    cfg = load_config(Path("configs/official.yaml"))
    y = torch.ones(6, 5)
    y[:, 4] = torch.tensor([98, 98, 98, 98, 98.00001525878906, 91])
    ref = phys_target(y, cfg)
    assert ref[-1].sum() == 0 and 0 < ref[-2].sum() < 0.99
    scales = training_scales(y)
    for fallback in [None, scales]:
        p = phys_target(y, cfg, mode="normalized", mad_fallback=fallback)
        torch.testing.assert_close(p.sum(1), torch.ones(6))
        assert not p.diag().any()
    with pytest.raises(ValueError):
        phys_target(y, cfg, mad_fallback=scales)
    with pytest.raises(ValueError):
        phys_target(y, cfg, mode="normalized", mad_fallback=torch.zeros(3))


def test_missing_constant_and_small_mad():
    cfg = load_config(Path("configs/paper.yaml"))
    y = torch.ones(4, 5, dtype=torch.float64)
    y[:, 1] = torch.nan
    y[:, 4] = torch.tensor([94.0, 98.0, -1.0, float("inf")])
    scale = training_scales(y)
    assert scale.tolist() == [1.0, 1.0, 2.0]
    y[:, 4] = torch.tensor([0.0, 1e-9, 2e-9, 1.0], dtype=y.dtype)
    p = phys_target(y, cfg, mode="normalized", mad_fallback=scale)
    assert p[0, 3] > 0.1
    torch.testing.assert_close(p.sum(1), torch.ones(4, dtype=y.dtype))
    assert torch.isfinite(p).all()
