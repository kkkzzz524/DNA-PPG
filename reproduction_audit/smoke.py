"""Lightweight read-only checks, from repository root."""

import json
import platform
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.metrics import mean_absolute_error, roc_auc_score
from threadpoolctl import threadpool_limits

from dna_ppg.alignment import (
    morph_target,
    objective,
    phys_target,
    similarity,
    tf_soft,
    weight,
)
from dna_ppg.models import load_pretrained
from dna_ppg.models.tfc import load_teacher
from dna_ppg.pretraining import PairSampler, Student
from scripts.ablate_5b import GROUPS, choose
from scripts.check_alignment import OFF, PAPER, compare, upstream
from scripts.compare_resnet import PATH, capture
from scripts.evaluate_5b import probe
from scripts.ppgbp import prepare
from scripts.sensitivity import groups_for, variants
from scripts.train_5b import view
from scripts.train_teacher import digest

A = Path(__file__).parent
T = A / "tables"
D = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
log = []


@contextmanager
def check(name, source, gpu=False):
    use = gpu and D == "cuda"
    if use:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    r = {
        "name": name,
        "source": source,
        "device": D if gpu else "cpu",
        "command": ".venv/Scripts/python reproduction_audit/smoke.py",
    }
    try:
        yield r
        if use:
            torch.cuda.synchronize()
        r.update(passed=True, error="")
    except Exception:
        r.update(passed=False, error=traceback.format_exc())
        raise
    finally:
        r.update(
            seconds=round(time.perf_counter() - t, 5),
            peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 2)
            if use
            else None,
        )
        log.append(r)
        (A / "logs/smoke.json").write_text(json.dumps(log, indent=2), encoding="utf8")
        print(name, r["passed"], r["seconds"], flush=True)


with check("environment", "scripts/verify.py:11-25") as r:
    r.update(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        gpu=torch.cuda.get_device_name() if D == "cuda" else None,
        upstream=subprocess.check_output(
            ["git", "-C", "reference/DNA-PPG", "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    lock = json.loads(Path("reference.json").read_text())
    assert r["upstream"] == lock["revision"]
with (
    check("read", "scripts/train_teacher.py:27-47") as r,
    np.load("data/5c/vital.npz") as d,
):
    ids = d["ids"]
    tr = np.flatnonzero(~np.isin(ids, d["held_ids"]))
    sampler = PairSampler(ids[tr].tolist(), 128, 42, official=True)
    sampler.set_epoch(1)
    idx = tr[next(iter(sampler))]
    x = d["x"][idx]
    y = torch.tensor(d["y"][idx]).to(D)
    subj = torch.tensor(ids[idx]).to(D)
    assert (subj[::2] == subj[1::2]).all() and len(np.unique(idx)) == 128
    r.update(x=x.shape, y=list(y.shape), unique_ids=len(subj.unique()))
with check("batch views", "scripts/train_5b.py:27-49", True) as r:
    rng = np.random.default_rng(43)
    a = view(x, rng)
    b = view(x, rng, (0.2, 0.1, 0.15, 0.25))
    assert torch.isfinite(a + b).all()
    r.update(input=x.shape, views=[list(t.shape) for t in (a, b)])
with check("checkpoints", "src/dna_ppg/models/checkpoint.py:12-22") as r:
    frozen = load_pretrained(PATH, sha256=lock["sha256"])
    meta = json.loads(Path("outputs/5c/validation.json").read_text())
    assert digest(Path("outputs/5c/teacher.pt")) == meta["sha256"]
    student = Student(OFF)
    ck = torch.load("outputs/5c/encoder.pt", map_location="cpu", weights_only=True)
    student.encoder.load_state_dict(ck["model"], strict=True)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    r.update(
        input="official,5C",
        output="strict",
        frozen_trainable=0,
        params=sum(p.numel() for p in frozen.parameters()),
        student_trainable=sum(
            p.numel() for p in student.parameters() if p.requires_grad
        ),
        paper_head=sum(p.numel() for p in Student(PAPER).head.parameters()),
    )
with check("backbone", "src/dna_ppg/models/backbones/resnet1d.py:48-81", True) as r:
    ref = upstream()
    old = ref.ResNet1D(
        in_channels=1,
        base_filters=32,
        kernel_size=3,
        stride=2,
        groups=1,
        n_block=18,
        n_classes=512,
    )
    old.load_state_dict(frozen.state_dict())
    old.eval().to(D)
    frozen.to(D)
    with torch.no_grad():
        old_out = capture(old, a[:8])
        out = capture(frozen, a[:8])
        err = max((old_out[k] - v).abs().max().item() for k, v in out.items())
        assert err < 1e-6
    r.update(
        input=list(a[:8].shape),
        layers={k: list(v.shape) for k, v in out.items()},
        max_abs=err,
    )
    student.train().to(D)
    z = student.encoder(a)[0]
    u = student.encoder(b)[0]
with check("TF-C", "src/dna_ppg/models/tfc.py:30-53", True) as r:
    net = load_teacher(Path("outputs/5c/teacher.pt"), D)
    v = net.features(torch.from_numpy(x).to(D))
    assert not v.requires_grad and v.std(dim=0).mean() > 0
    r.update(
        input=x.shape,
        features=list(v.shape),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        mean_sd=v.std(dim=0).mean().item(),
    )
with check("TF-Soft + Morph", "src/dna_ppg/alignment.py:13-56") as r:
    vectors = torch.tensor([[1.0, 0], [0, 1], [0.8, 0.6], [-1, 0]], dtype=torch.float64)
    labels = torch.tensor([1, 1, 2, 2])
    sim = similarity(vectors)
    soft = tf_soft(vectors)
    target = morph_target(labels, vectors, PAPER)
    raw = torch.tensor(
        [[0, 1, 0.04, 0], [1, 0, 0.03, 0], [0.04, 0.03, 0, 1], [0, 0, 1, 0]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(target, raw / raw.sum(1, keepdim=True))
    r.update(input=[4, 2], cos=sim.tolist(), soft=soft.tolist(), output=target.tolist())
with check("Phys-Align four cases", "src/dna_ppg/alignment.py:60-143") as r:
    vals = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 2.0, 1.0],
            [2.0, 3.0, -1.0],
            [-1.0, 4.0, 2.0],
            [-1.0, 2.0, 0.0],
            [-1.0, 4.0, 2.0],
        ],
        dtype=torch.float64,
    )
    yy = torch.zeros((6, 5), dtype=torch.float64)
    yy[:, [1, 3, 4]] = vals
    manual = np.array(
        [
            [-1, np.nan, -1],
            [0, -1, 0],
            [1, 0, np.nan],
            [np.nan, 1, 1],
            [np.nan, -1, -1],
            [np.nan, 1, 1],
        ]
    )
    cost = np.array(
        [
            [
                np.mean(
                    [
                        2
                        if np.isnan(i) and np.isnan(j)
                        else (
                            j * j + 1
                            if np.isnan(i)
                            else i * i + 1
                            if np.isnan(j)
                            else (i - j) ** 2
                        )
                        for i, j in zip(l, h, strict=True)
                    ]
                )
                for l in manual
            ]
            for h in manual
        ]
    )
    w = np.exp(-cost / 2)
    np.fill_diagonal(w, 0)
    p = phys_target(yy, PAPER)
    err = np.abs(p.numpy() - w / w.sum(1, keepdims=True)).max()
    assert err < 1e-12
    r.update(
        input=vals.tolist(), distance=cost.tolist(), output=p.tolist(), max_abs=err
    )
with check(
    "joint + ablation gates",
    "src/dna_ppg/alignment.py:162-191; scripts/ablate_5b.py:37-42,97-113",
    True,
) as r:
    loss = objective(z, u, subj, y, v, OFF, 7060, 14120)
    torch.testing.assert_close(loss.total, 0.3 * loss.morph + 0.7 * loss.phys)
    gates = {}
    for name, (m, soft_enabled, h) in GROUPS.items():
        obj = objective(z, u, subj, y, v if soft_enabled else None, OFF, 7060, 14120)
        grads = torch.autograd.grad(
            choose(name, obj), (z, u), retain_graph=True, allow_unused=True
        )
        gates[name] = [g is not None and g.norm().item() > 0 for g in grads]
        assert gates[name] == [m, h]
    r.update(
        input=list(z.shape),
        outputs=[float(t.detach()) for t in loss[:3]],
        alpha=loss.alpha,
        active=gates,
        schedule=[weight(i, 14120, OFF) for i in (0, 3530, 7060, 14119)],
    )
with check("backward", "scripts/train_5b.py:178-194", True) as r:
    param = student.encoder.first_block_conv.conv.weight
    gm, gp = [
        torch.autograd.grad(t, param, retain_graph=True)[0]
        for t in (loss.morph, loss.phys)
    ]
    loss.total.backward()
    torch.testing.assert_close(param.grad, 0.3 * gm + 0.7 * gp, atol=1e-4, rtol=1e-3)
    assert all(
        torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None
    )
    assert min(gm.norm(), gp.norm()) > 0
    r.update(
        first_conv=list(param.shape),
        norms=[t.norm().item() for t in (gm, gp, param.grad)],
        unused=[k for k, p in student.named_parameters() if p.grad is None],
    )
with check(
    "paper oracle and official gradients", "scripts/check_alignment.py:28-236"
) as r:
    r.update(profile="unit tests, synthetic", comparison=compare("cpu", ref))
with check(
    "downstream PPG-BP", "scripts/ppgbp.py:50-99; scripts/expand_vital.py:75-95", True
) as r:
    assert Path("data/raw/ppgbp.zip").exists()
    df, sig, lens = prepare()
    groups = groups_for(*dict(variants(sig, lens)).values())
    net = load_pretrained(
        Path("outputs/5c/encoder.pt"),
        sha256=digest(Path("outputs/5c/encoder.pt")),
        device=D,
    )
    with torch.no_grad(), threadpool_limits(limits=1):
        h = (
            torch.cat(
                [
                    net.extract_features(t.to(D)).cpu()
                    for t in torch.from_numpy(sig[:, None]).split(32)
                ]
            )
            .numpy()
            .reshape(-1, 3, 512)
            .mean(1)
            .astype(float)
        )
        pred = probe(df, groups, {"5C": h}, output=A / "logs")
    refp = pd.read_csv("outputs/5c/predictions.csv")
    keys = ["target", "subject", "seed", "fold", "group"]
    diff = (pred.set_index(keys).prediction - refp.set_index(keys).prediction).abs()
    assert diff.notna().all() and len(diff) == 1971
    np.save(A / "logs/features.npy", h)
    with torch.no_grad(), threadpool_limits(limits=1):
        net.cpu()
        h2 = (
            torch.cat(
                [
                    net.extract_features(t)
                    for t in torch.from_numpy(sig[:, None]).split(32)
                ]
            )
            .numpy()
            .reshape(-1, 3, 512)
            .mean(1)
            .astype(float)
        )
        pred2 = probe(df, groups, {"5C": h2}, output=A / "logs")
    delta = (pred2.set_index(keys).prediction - refp.set_index(keys).prediction).abs()
    r.update(
        cpu_max_abs=delta.max(),
        cpu_mean_abs=delta.mean(),
        features_max_abs=abs(h - h2).max(),
    )
    r.update(
        input=sig.shape,
        features=h.shape,
        output=len(diff),
        max_abs=diff.max(),
        mean_abs=diff.mean(),
        unique_groups=len(set(groups)),
        raw_lengths=np.unique(lens, return_counts=True)[1].tolist(),
    )
with check("metrics", "scripts/stage7_stats.py:89-165") as r:
    c = pd.read_csv("outputs/stage6/wesad/predictions.csv").query(
        "model=='5C' and task=='valence' and seed==42"
    )
    pos = c.prediction[c.truth == 1].to_numpy()
    neg = c.prediction[c.truth == 0].to_numpy()
    diff = pos[:, None] - neg
    auc = roc_auc_score(c.truth, c.prediction)
    mae = mean_absolute_error(pred.truth, pred.prediction)
    np.testing.assert_allclose(
        [auc, mae],
        [
            ((diff > 0) + 0.5 * (diff == 0)).mean(),
            np.mean(abs(pred.truth - pred.prediction)),
        ],
    )
    r.update(input=[len(c), len(pred)], auroc=auc, mae_arithmetic_check=mae)
