import hashlib
import json
from pathlib import Path

import pytest
import torch

from dna_ppg.models import ResNet1D, load_pretrained

ROOT = Path(__file__).resolve().parents[1]


def test_training():
    model = ResNet1D()
    assert sum(p.numel() for p in model.parameters()) == 4993024
    assert len(model.basicblock_list) == 18
    x = torch.randn(2, 1, 1250, requires_grad=True)
    dense, pooled = model(x)
    assert dense.shape == pooled.shape == (2, 512)
    dense.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert model.dense.weight.grad is not None


@pytest.mark.parametrize("shape", [(1, 1250), (2, 2, 1250), (2, 1, 0)])
def test_invalid(shape):
    with pytest.raises(ValueError, match="Expected"):
        ResNet1D()(torch.empty(shape))


def test_reject_partial_or_corrupt(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_pretrained(path, sha256="0" * 64)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pretrained(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_published_checkpoint():
    path = ROOT / "checkpoints/dna_ppg.pt"
    if not path.exists():
        pytest.skip("Run scripts/restore.ps1 for the official checkpoint")
    lock = json.loads((ROOT / "reference.json").read_text("utf8"))
    model = load_pretrained(path, sha256=lock["sha256"])
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert len(model.state_dict()) == 266
    x = torch.randn(1, 1, 1250)
    dense, pooled = model(x)
    torch.testing.assert_close(model.extract_features(x), dense)
    torch.testing.assert_close(dense, model.dense(pooled))
    assert not torch.allclose(dense, pooled)
