import pandas as pd
import pytest

from scripts.transfer_split import classify, lock, split_people, verify


def test_order_independent_partitions():
    ids = list(range(98))
    split = split_people(ids)
    assert split == split_people(ids[::-1] + ids)
    assert pd.Series(split).value_counts().to_dict() == {
        "train": 68,
        "val": 15,
        "test": 15,
    }


def test_reused_waves_and_offsets():
    df = pd.DataFrame(
        {
            "wave_hash": list("aabcd"),
            "level": ["10s"] * 4 + ["5s"],
            "delta": [0, 1, -300, 301, 0],
        }
    )
    assert classify(df).tolist() == ["reused", "reused", "included", "offset", "short"]


def test_changed_artifact(tmp_path):
    p = tmp_path / "signals"
    p.write_bytes(b"a")
    lock(tmp_path, [p.name])
    verify(tmp_path)
    p.write_bytes(b"b")
    with pytest.raises(ValueError, match="Modified"):
        verify(tmp_path)
