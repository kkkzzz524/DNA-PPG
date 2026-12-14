"""Polynomial NT-Xent as used by the DNA-PPG TF-C baseline."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .models.tfc import TFC


def poly(a: Tensor, b: Tensor, tau: float = 0.2) -> Tensor:
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2 or tau <= 0:
        raise ValueError("Expected two matching batches and positive temperature")
    n = len(a)
    z = F.normalize(torch.cat((b, a)), dim=1, eps=1e-8)
    sim = (z @ z.T) / tau
    positive = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    logp = sim.fill_diagonal_(-torch.inf).log_softmax(1).gather(1, positive[:, None])
    return -logp.mean() + 1 - n * logp.exp().mean() / (2 * n - 1)


def teacher_loss(
    model: TFC, a: Tensor, b: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t, zt, f, zf = model(a, torch.fft.fft(a, dim=-1).abs())
    u, _, g, _ = model(b, torch.fft.fft(b, dim=-1).abs())
    time, freq, cross = poly(t, u), poly(f, g), poly(zt, zf)
    return 0.2 * (time + freq) + cross, time, freq, cross
