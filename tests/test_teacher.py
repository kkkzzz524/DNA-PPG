import ast
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from dna_ppg.tfc_loss import poly
from scripts.prepare_vital import windows
from scripts.train_teacher import split


def test_reference_poly():
    ref = Path("reference/DNA-PPG")
    file = "baselines/TFC/tfc_utils.py"
    if not (ref / file).exists():
        pytest.skip("Restore pinned source to check TF-C")
    rev = json.loads(Path("reference.json").read_text())["revision"]
    subprocess.run(
        ["git", "-C", str(ref), "diff", "--exit-code", rev, "--", file], check=True
    )
    tree = ast.parse((ref / file).read_text("utf8"))
    tree.body = [
        node for node in tree.body if getattr(node, "name", "") == "NTXentLoss_poly"
    ]
    env = {"torch": torch, "np": np}
    exec(compile(tree, file, "exec"), env)  # noqa: S102 - pinned upstream class
    torch.manual_seed(42)
    a, b = [
        torch.randn(8, 32, dtype=torch.float64, requires_grad=True) for _ in range(2)
    ]
    actual = poly(a, b)
    expected = env["NTXentLoss_poly"]("cpu", 8, 0.2, True)(a, b)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (a, b)),
        torch.autograd.grad(expected, (a, b)),
        atol=1e-10,
        rtol=0,
    )


def test_contiguous():
    s = np.sin(np.arange(11000) * 0.02)
    s[5000:6000] = np.nan
    assert [start for start, _ in windows(s)] == [0, 12]
    assert not list(windows(np.ones(11000)))


def test_isolation(tmp_path):
    path = tmp_path / "tiny.npz"
    ids = np.repeat(np.arange(12), 4)
    np.savez(path, ids=ids, x=np.zeros((len(ids), 1, 1250)))
    _, train, val = split(path)
    assert not set(ids[train]) & set(ids[val])
