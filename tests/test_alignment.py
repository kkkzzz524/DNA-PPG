from pathlib import Path

import pytest
import torch

from dna_ppg.alignment import (
    info_nce,
    morph_target,
    objective,
    phys_target,
    tf_soft,
    weight,
)
from dna_ppg.config import load_config
from dna_ppg.models.tfc import TFC, load_teacher
from dna_ppg.pretraining import PairSampler, views

CFG = Path(__file__).resolve().parents[1] / "configs"
P = load_config(CFG / "paper.yaml")
O = load_config(CFG / "official.yaml")


def test_sampler():
    ids = [("a", 1)] * 7 + [("b", 1)] * 4 + [("a", 2)] * 3
    s = PairSampler(ids, 4)
    rows = list(s)
    assert rows == list(s) and len(rows) == len(s) == 3
    assert len({j for row in rows for j in row}) == 12
    for a, b, c, d in rows:
        assert ids[a] == ids[b] != ids[c] == ids[d]
    s.set_epoch(1)
    assert rows != list(s)
    with pytest.raises(ValueError):
        PairSampler(ids, 5)


def test_soft_threshold_and_positives():
    ids = torch.tensor([1, 1, 2, 2])
    v = torch.tensor([[1.0, 0], [0, 1], [1, 0], [-1, 0]])
    assert not tf_soft(v, 1.0).any()
    w = morph_target(ids, v, P)
    torch.testing.assert_close(w[0], torch.tensor([0, 1, 0.05, 0]) / 1.05)
    torch.testing.assert_close(w.sum(1), torch.ones(4))
    with pytest.raises(ValueError):
        morph_target(torch.ones(4), v, P)
    torch.testing.assert_close(
        morph_target(torch.ones(4), v, O), (1 - torch.eye(4)) / 3
    )


@pytest.mark.parametrize("cfg", [P, O])
def test_missing_and_zero_mad(cfg):
    y = torch.ones(4, 5)
    y[:, 1] = torch.nan
    y[1, 3] = -1
    target = phys_target(y, cfg)
    assert torch.isfinite(target).all() and not target.diagonal().any()
    torch.testing.assert_close(target.sum(1), torch.ones(4))
    y[1, 4] = -1
    with pytest.raises(ValueError):
        phys_target(y, cfg)


def test_no_teacher_and_schedule():
    ids = torch.tensor([0, 0, 1, 1])
    x = torch.randn(4, 12, requires_grad=True)
    losses = objective(x, x, ids, torch.ones(4, 5), None, P, 0, 11)
    torch.testing.assert_close(losses.total, info_nce(x, ids))
    losses.total.backward()
    assert torch.isfinite(x.grad).all()
    assert weight(5, 11, P) == 0.35 and weight(10, 11, P) == 0.7
    assert weight(5, 10, O) == weight(9, 10, O) == 0.7
    with pytest.raises(ValueError):
        weight(10, 10, O)


def test_views():
    x = torch.randn(8, 1, 1250)
    old = x.clone()
    a, b = views(x, O, 11)
    assert torch.equal(a, views(x, O, 11)[0])
    assert torch.equal(x, old) and not torch.equal(a, b)
    c, d = views(x, P, 11)
    assert c is d and c.shape == x.shape and torch.isfinite(c).all()


def test_teacher_checkpoint(tmp_path):
    teacher = TFC()
    path = tmp_path / "teacher.pt"
    x = torch.randn(2, 1, 1250)
    with pytest.raises(RuntimeError):
        teacher.features(x)
    torch.save(
        {"model": {"module." + k: t for k, t in teacher.state_dict().items()}}, path
    )
    loaded = load_teacher(path)
    assert loaded.features(x).shape == (2, 256)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
