import numpy as np
import pandas as pd
import pytest

from scripts.wrist_data import process, valid_ecsmp
from scripts.wrist_eval import aggregate, binary, splits


def test_fold_subject_disjointness():
    ids = np.repeat(np.arange(15), 5)
    count = np.zeros(len(ids))
    for _, _, a, b in splits(ids):
        assert not set(ids[a]) & set(ids[b])
        count += b
    assert (count == 3).all()


def test_train_only_thresholds():
    x = np.arange(10, dtype=float)
    a = x < 7
    for q in [True, False]:
        y = binary(x, a, q)
        z = binary(np.where(a, x, -100), a, q)
        np.testing.assert_equal(y[a], z[a])


def test_wrist_windows():
    t = np.arange(640) / 64
    x = np.sin(2 * np.pi * 1.2 * t)
    assert valid_ecsmp(x)
    assert not valid_ecsmp(x * 0)
    assert process(x[None]).shape == (1, 1250)
    assert np.all(process(x[None, :512])[:, :125] == 0)
    with pytest.raises(ValueError):
        process(x[None, :128])


def test_period_means_align():
    df = pd.DataFrame(
        {"subject": ["S2", "S1", "S2"], "period": ["b", "a", "b"], "valence": [1, 2, 1]}
    )
    d, x = aggregate("wesad", df, np.array([[1], [9], [5]]))
    assert dict(zip(d.subject, x[:, 0], strict=True)) == {"S1": 9, "S2": 3}


def test_mirror_priority_and_version(monkeypatch):
    import hashlib

    from scripts import fetch_wrist as fetch

    tuna = "https://mirrors.tuna.tsinghua.edu.cn/test.zip"
    ali = "https://mirrors.aliyun.com/test.zip"
    monkeypatch.setenv("DNA_PPG_DALIA_TUNA", tuna)
    monkeypatch.setenv("DNA_PPG_DALIA_ALIYUN", ali)
    urls = fetch.candidates("dalia", "publisher")
    assert urls == [tuna, ali, "publisher"]
    monkeypatch.setattr(
        fetch, "read_range", lambda url, span, size: b"old" if url == tuna else b"new"
    )
    assert fetch.select_source(urls, 3, hashlib.sha256(b"new").hexdigest()) == (
        b"new",
        ali,
    )
    with pytest.raises(ValueError):
        fetch.select_source(urls, 3, "invalid")
    monkeypatch.setenv("DNA_PPG_DALIA_TUNA", "http://example.org/test")
    with pytest.raises(ValueError):
        fetch.candidates("dalia", "publisher")


def test_dalia_weighting_and_leakage():
    from scripts.audit_dalia import MODELS, audit

    ids = np.array([*range(15), 0])
    windows = pd.DataFrame({"subject": ids, "HR": 70.0})
    frames = [
        pd.DataFrame(
            {
                "subject": ids,
                "row": np.arange(16),
                "fold": ids % 5,
                "model": m,
                "seed": s,
                "truth": 70.0,
                "prediction": 70.0 + (ids == 0),
            }
        )
        for m in MODELS
        for s in [42, 43, 44]
    ]
    frame = pd.concat(frames, ignore_index=True)
    summary = audit(frame, windows)
    np.testing.assert_allclose(summary.window_mae, 2 / 16)
    np.testing.assert_allclose(summary.participant_mae, 1 / 15)
    frame.loc[0, "fold"] = 2
    with pytest.raises(ValueError, match="crossed"):
        audit(frame, windows)
