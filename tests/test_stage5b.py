import json

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import train_5b
from scripts.evaluate_5b import contrasts, geometry, probe


def test_transform_stable_and_nonmutating():
    x = np.linspace(-2, 2, 1250, dtype=np.float32)[None, None].repeat(8, axis=0)
    original = x.copy()
    a, b = [train_5b.view(x, np.random.default_rng(7), (1, 1, 1, 1)) for _ in range(2)]
    torch.testing.assert_close(a, b)
    assert a.shape == x.shape and torch.isfinite(a).all()
    np.testing.assert_array_equal(x, original)


def test_teacher_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(train_5b, "OUT", tmp_path)
    path = tmp_path / "teacher.pt"
    path.write_bytes(b"test")
    (tmp_path / "validation.json").write_text(
        json.dumps({"passed": True, "sha256": train_5b.digest(path), "data": "dataset"})
    )
    assert train_5b.verified_teacher("dataset") == path
    with pytest.raises(RuntimeError):
        train_5b.verified_teacher("other")
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        train_5b.verified_teacher("dataset")


def test_rank():
    x = torch.tensor([[1.0, 0], [1.0, 0], [-1.0, 0], [-1.0, 0]])
    result = geometry(x, np.array([1, 1, 2, 2]))
    assert result["rank"] == pytest.approx(1.0)
    assert result["within"] == pytest.approx(1.0) and result[
        "between"
    ] == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        geometry(torch.ones_like(x), np.array([1, 1, 2, 2]))


def test_nested(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.evaluate_5b.OUT", tmp_path)
    ids = np.arange(30)
    df = pd.DataFrame(
        {"id": ids, "split": "train", "SBP": ids + 100, "DBP": ids + 70, "HR": ids + 65}
    )
    groups = ids.copy()
    groups[1] = 0
    x = np.random.default_rng(43).normal(size=(30, 8))
    result = probe(df, groups, {"random": x, "official": x, "5B": x})
    assert contrasts(result).delta.abs().max() == 0
    folds = pd.read_csv(tmp_path / "folds.csv")
    assert folds.groupby(["seed", "fold", "group"]).inner.nunique().max() == 1
