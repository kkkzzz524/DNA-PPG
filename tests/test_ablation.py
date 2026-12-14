import numpy as np
import pandas as pd
import pytest
import torch

from dna_ppg.alignment import Losses
from scripts.ablate_5b import GROUPS, choose, init_hash
from scripts.score_ablation import PAIRS, paired


@pytest.mark.parametrize(
    "name,weights",
    [
        ("S1", (1.0, 0.0)),
        ("S2", (1.0, 0.0)),
        ("S3", (0.0, 1.0)),
        ("S4", (0.3, 0.7)),
        ("Full", (0.3, 0.7)),
    ],
)
def test_active_gradients(name, weights):
    m = torch.tensor(1.0, requires_grad=True)
    p = torch.tensor(2.0, requires_grad=True)
    parts = Losses(0.3 * m + 0.7 * p, m, p, 0.7)
    grads = torch.autograd.grad(choose(name, parts), (m, p), allow_unused=True)
    assert [float(g) if g is not None else 0.0 for g in grads] == pytest.approx(weights)
    assert GROUPS[name][1] == (name in ("S2", "Full"))


def test_hash_covers_buffers():
    net = torch.nn.BatchNorm1d(4)
    old = init_hash(net)
    net.running_mean.add_(1)
    assert old != init_hash(net)


def test_bootstrap_direction():
    rows = []
    for task in ("SBP", "DBP", "HR"):
        for model in [*GROUPS, "random"]:
            for i in range(8):
                rows.append([i // 2, i, task, model, 1 if model == "Full" else 2])
    frame = pd.DataFrame(
        rows, columns=["group", "subject", "target", "model", "absolute"]
    )
    result = paired(frame)
    assert len(result) == 3 * len(PAIRS)
    assert np.all(
        result.loc[result.new == "Full", ["delta", "low", "high"]].to_numpy() == -1
    )
    with pytest.raises(ValueError):
        paired(frame.iloc[1:])
