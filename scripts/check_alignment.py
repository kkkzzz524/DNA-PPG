"""Run from project root. Compare independent paper math and pinned upstream code."""

import ast
import json
import math
import random
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Sampler

from dna_ppg.alignment import info_nce, morph_target, objective, phys_target, weight
from dna_ppg.config import load_config
from dna_ppg.models.tfc import TFC
from dna_ppg.pretraining import PairSampler, Student, augment, train_step, views

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/DNA-PPG"
LOCK = json.loads((ROOT / "reference.json").read_text("utf8"))
PAPER = load_config(ROOT / "configs/paper.yaml")
OFF = load_config(ROOT / "configs/official.yaml")


def upstream():
    paths = [
        "dataset.py",
        "losses.py",
        "models/resnet.py",
        "utilities.py",
        "train.py",
        "augmentations.py",
    ]
    subprocess.run(
        ["git", "-C", str(REF), "diff", "--exit-code", LOCK["revision"], "--", *paths],
        check=True,
    )
    env = {
        "torch": torch,
        "np": np,
        "F": F,
        "Sampler": Sampler,
        "random": random,
        "math": math,
    }
    for file, names in [
        ("dataset.py", ["SubjectBatchSampler"]),
        (
            "losses.py",
            [
                "_pairwise_cosine_sim",
                "_softmax_without_diag",
                "_row_normalize",
                "_robust_batch_stats",
                "_physio_weight_matrix",
                "loss_morph",
                "loss_phys",
            ],
        ),
        ("utilities.py", ["extract_tfc_features"]),
        ("train.py", ["train_step"]),
    ]:
        tree = ast.parse((REF / file).read_text("utf8"))
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        exec(compile(tree, file, "exec"), env)  # noqa: S102 - pinned definitions checked above
    env.update(runpy.run_path(str(REF / "models/resnet.py")))
    return SimpleNamespace(**env)


def oracle(z, v, y):
    """Scalar pair loops independent of tensorized implementation. Pairs adjacent."""

    def cosine(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    x = y[:, [1, 3, 4]].copy()
    x[x == -1] = np.nan
    x -= np.nanmedian(x, axis=0)
    x /= np.nanmedian(abs(x), axis=0)
    n = len(z)
    m, p, q = np.zeros((3, n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            q[i, j] = np.exp(cosine(z[i], z[j]) / 0.1)
            s = cosine(v[i], v[j])
            m[i, j] = 1 if i // 2 == j // 2 else (0.05 * s if s > 0.5 else 0.0)
            dist = 0.0
            for a, b in zip(x[i], x[j], strict=True):
                if np.isnan(a):
                    dist += 2 if np.isnan(b) else 1 + b * b
                else:
                    dist += 1 + a * a if np.isnan(b) else (a - b) ** 2
            p[i, j] = np.exp(-dist / 6)
    for arr in (q, m, p):
        arr /= arr.sum(axis=1, keepdims=True)
    np.fill_diagonal(q, 1)
    ce = lambda t: -(t * np.log(q)).sum() / n
    return m, p, ce(m), ce(p), -np.log(q[np.arange(n), np.arange(n) ^ 1]).mean()


def compare(device, ref):
    report = {}

    def check(key, a, b, tol=1e-9):
        a = torch.as_tensor(a, dtype=torch.float64, device="cpu")
        b = torch.as_tensor(b, dtype=torch.float64, device="cpu")
        torch.testing.assert_close(a, b, atol=tol, rtol=tol, msg=key)
        report[key] = (a - b).abs().max().item()

    torch.manual_seed(73)
    ids = torch.arange(4, device=device).repeat_interleave(2)
    z = torch.randn(8, 16, device=device, dtype=torch.float64, requires_grad=True)
    u = torch.randn_like(z, requires_grad=True)
    v = torch.randn(8, 5, device=device, dtype=z.dtype)
    v[2] = v[0]
    y = torch.randn_like(v) + 10
    y[0, 1] = torch.nan
    y[1, 1] = -1
    y[2, 3] = -1
    m, p, lm, lp, nce = oracle(
        z.detach().cpu().numpy(), v.cpu().numpy(), y.cpu().numpy()
    )
    out = objective(z, z, ids, y, v, PAPER, 3, 11)
    check("paper_M", morph_target(ids, v, PAPER), m)
    check("paper_P", phys_target(y, PAPER), p)
    check("paper_NCE", info_nce(z, ids), nce)
    check(
        "paper_losses",
        [out.morph.item(), out.phys.item(), out.total.item()],
        [lm, lp, 0.79 * lm + 0.21 * lp],
    )
    ref_m = ref.loss_morph(z, ids.tolist(), v)
    ref_p = ref.loss_phys(u, y)
    comp = objective(z, u, ids, y, v, OFF, 3, 10)
    a = 0.7 * (1 - math.cos(math.pi * 3 / 5)) / 2
    expected = (1 - a) * ref_m + a * ref_p
    check(
        "official_losses", torch.stack(comp[:3]), torch.stack([expected, ref_m, ref_p])
    )
    check(
        "official_gradients",
        torch.stack(torch.autograd.grad(comp.total, (z, u))),
        torch.stack(torch.autograd.grad(expected, (z, u))),
    )
    check(
        "schedule",
        [weight(i, 10, OFF) for i in range(10)],
        [0.35 * (1 - math.cos(math.pi * min(i / 5, 1))) for i in range(10)],
    )
    cfg = {
        "base_filters": 32,
        "kernel_size": 3,
        "stride": 2,
        "groups": 1,
        "n_block": 18,
        "n_classes": 512,
    }
    original = ref.TFCResNet(cfg).eval().to(device)
    teacher = TFC().eval().requires_grad_(False).to(device)
    teacher.load_state_dict(original.state_dict(), strict=True)
    raw = torch.randn(8, 1, 1250)
    x = raw.to(device)
    check("teacher", teacher.features(x), ref.extract_tfc_features(original, x), 1e-6)
    for profile in (PAPER, OFF):
        student = Student(profile).to(device)
        before = student.encoder.dense.weight.detach().clone()
        opt = torch.optim.Adam(student.parameters(), lr=0.001)
        state = {k: t.clone() for k, t in teacher.state_dict().items()}
        if profile == OFF:
            baseline = ref.ResNet1D(in_channels=1, **cfg).to(device)
            baseline.load_state_dict(student.encoder.state_dict())
            va, vb = views(raw, OFF, 17)
            batch = {
                "signal": raw,
                "ssl_signal": va,
                "sup_signal": vb,
                "subject_id": ids.tolist(),
                "numeric": y.float(),
                "sample_id": list(range(len(ids))),
            }
            torch.manual_seed(95)
            losses = ref.train_step(
                baseline,
                batch,
                torch.optim.Adam(baseline.parameters(), lr=0.001),
                device,
                tfc_model=original,
                ssl_weight=1 - a,
                sup_weight=a,
                mode="resnet1d",
            )
            torch.manual_seed(95)
        values = train_step(student, opt, raw, ids, y.float(), teacher, 3, 10, 17)
        if torch.equal(before, student.encoder.dense.weight) or any(
            not torch.equal(state[k], t) for k, t in teacher.state_dict().items()
        ):
            raise AssertionError("Unexpected student/teacher update")
        if profile == OFF:
            check("train_step", torch.stack(values[:3]), losses, 1e-6)
            delta = max(
                (t - baseline.state_dict()[k]).abs().max().item()
                for k, t in student.encoder.state_dict().items()
            )
            print(device, delta, report["train_step"])
            check("adam_state_max", delta, 0.0, 1e-6)
        report[profile.profile + "_smoke_loss"] = values.total.item()
    return report


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ref = upstream()
    ids = [1] * 5 + [2] * 6 + [3] * 3 + [4] * 7
    data = SimpleNamespace(samples=[{"subject_id": i} for i in ids])
    if list(PairSampler(ids, 6, official=True)) != list(
        ref.SubjectBatchSampler(data, 6)
    ):
        raise AssertionError("Sampler mismatch")
    aug = runpy.run_path(str(REF / "augmentations.py"))
    x = torch.linspace(-2, 2, 1250)[None]
    np.random.seed(19)
    old = x.numpy()
    for op in [
        aug["GaussianNoise"](),
        aug["TimeWarp"](),
        aug["Scaling"](),
        aug["TSRandomCropPad"](0.5),
    ]:
        old = op(old)
    new = augment(
        x,
        np.random.RandomState(19),
        (1.0, 1.0, 1.0, 1.0),
        torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(old, new)
    result = {
        "revision": LOCK["revision"],
        "teacher": "shared random state",
        "sampler": True,
        "augmentation_max_abs": (old - new).abs().max().item(),
    }
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        result[device] = compare(device, ref)
    print(result)
    path = ROOT / "outputs/alignment.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
