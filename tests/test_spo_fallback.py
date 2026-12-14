from pathlib import Path

import pytest
import torch

from dna_ppg.alignment import phys_target
from dna_ppg.config import load_config
from scripts.ablate_5b import training_spo_scale


def labels(values):
    x = torch.full((len(values), 5), float("nan"))
    x[:, 1] = 80
    x[:, 3] = 70
    x[:, 4] = torch.tensor(values)
    return x


def test_training_scale_ignores_missing():
    assert training_spo_scale(labels([94, 98, -1, float("nan")])) == 2
    with pytest.raises(ValueError):
        training_spo_scale(labels([98, 98]))


def test_zero_mad_rescues_isolated_anchor():
    cfg = load_config(Path("configs/official.yaml"))
    y = labels([98, 98, 98, 94])
    assert phys_target(y, cfg)[3].sum() == 0
    fixed = phys_target(y, cfg, spo_scale=2.0)
    torch.testing.assert_close(fixed.sum(1), torch.ones(4))
    assert not fixed.diag().any()
    with pytest.raises(ValueError):
        phys_target(y, cfg, spo_scale=0.0)


def test_positive_mad_unchanged():
    cfg = load_config(Path("configs/official.yaml"))
    y = labels([94, 96, 98, 99])
    assert torch.equal(phys_target(y, cfg), phys_target(y, cfg, spo_scale=2.0))


@pytest.mark.parametrize("values", [[98, 98, 98, 94], [94, 96, 98, 99]])
def test_stable_changes_only_zero_rows(values):
    cfg = load_config(Path("configs/official.yaml"))
    y = labels(values)
    ref = phys_target(y, cfg)
    stable = phys_target(y, cfg, mode="stable")
    ok = ref.sum(1) > 0
    assert torch.equal(stable[ok], ref[ok])
    assert not stable.diag().any()
    torch.testing.assert_close(stable.sum(1), torch.ones(4))


def test_adaptive_no_reliable_signal_is_uniform():
    cfg = load_config(Path("configs/official.yaml"))
    y = labels([98, 98, 98, 94])
    expected = (1 - torch.eye(4)) / 3
    torch.testing.assert_close(phys_target(y, cfg, mode="adaptive"), expected)


def test_adaptive_ignores_degenerate_dimension():
    cfg = load_config(Path("configs/official.yaml"))
    y = labels([98, 98, 98, 94])
    y[:, 3] = torch.tensor([60, 65, 70, 90])
    w = phys_target(y, cfg, mode="adaptive")
    assert w[0, 1] > w[0, 3]
    y[:, 4] = torch.nan
    torch.testing.assert_close(w, phys_target(y, cfg, mode="adaptive"))
