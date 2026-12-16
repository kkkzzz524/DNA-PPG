import pytest
import torch

from dna_ppg.pretraining import PairSampler
from scripts.stage9_paper import check_pairs, learning_rate, restore, run


def test_paper_rate_endpoints():
    rates = [learning_rate(i, 7060) for i in range(7060)]
    assert rates[0] == rates[-1] == 0
    assert rates.index(max(rates)) == 353
    assert rates[353] == pytest.approx(0.001)
    assert rates[:354] == sorted(rates[:354])
    assert rates[353:] == sorted(rates[353:], reverse=True)
    with pytest.raises(ValueError):
        learning_rate(7060, 7060)


def test_paper_batch_is_unique():
    ids = torch.arange(176).repeat_interleave(6)
    sampler = PairSampler(ids.tolist(), 256, 42, official=False)
    batches = list(sampler)
    assert len(batches) == len(sampler) > 0
    for rows in batches:
        check_pairs(ids[rows])
    assert len({i for b in batches for i in b}) == len(batches) * 256
    for invalid in [[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 2]]:
        with pytest.raises(ValueError):
            check_pairs(torch.tensor(invalid))


def test_checkpoint_restores_next_adam_update(tmp_path):
    def make():
        model = torch.nn.Linear(3, 1)
        return model, torch.optim.Adam(model.parameters(), lr=0.001)

    def update(net, opt):
        opt.zero_grad()
        net(torch.ones(2, 3)).square().sum().backward()
        opt.step()

    first, optimizer = make()
    update(first, optimizer)
    path = tmp_path / "last.pt"
    meta = {"batches": 1, "teacher": "mock"}
    state = {
        "meta": meta,
        "records": [{"step": 0}],
        "model": first.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(state, path)
    second, resumed = make()
    with pytest.raises(ValueError, match="Checkpoint"):
        restore(path, {**meta, "teacher": "changed"}, second, resumed)
    assert len(restore(path, meta, second, resumed)) == 1
    update(first, optimizer)
    update(second, resumed)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.save({**state, "records": []}, path)
    with pytest.raises(ValueError, match="Incomplete"):
        restore(path, meta, second, resumed)


def test_resume_requires_explicit_training():
    with pytest.raises(ValueError, match="training"):
        run(resume=True)
