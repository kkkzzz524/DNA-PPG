"""CPU view generation, paired sampling and one DNA-PPG optimization step."""

import heapq
import random
from collections.abc import Hashable, Iterator, Sequence

import numpy as np
import torch
from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]
from torch import Tensor, nn
from torch.utils.data import Sampler

from .alignment import Losses, objective
from .config import TrainingConfig
from .models import ResNet1D
from .models.tfc import TFC, projection


class PairSampler(Sampler[list[int]]):
    """Supply source-qualified identities. Discard odd tails and partial batches."""

    def __init__(
        self,
        ids: Sequence[Hashable],
        batch_size: int,
        seed: int = 42,
        *,
        official: bool = False,
    ) -> None:
        if batch_size < 4 or batch_size % 2:
            raise ValueError("Expected even batch_size >=4")
        self.groups: dict[Hashable, list[int]] = {}
        for i, key in enumerate(ids):
            self.groups.setdefault(key, []).append(i)
        self.seed = seed
        self.epoch = 0
        self.size = batch_size
        self.official = official

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups = list(self.groups.values())
        rng.shuffle(groups)
        queues = []
        for group in groups:
            rows = group.copy()
            rng.shuffle(rows)
            if len(rows) >= 2:
                queues.append([rows[i : i + 2] for i in range(0, len(rows) - 1, 2)])
        n = self.size // 2
        if self.official:
            pairs = [pair for q in queues for pair in q]
            rng.shuffle(pairs)
            for i in range(0, len(pairs) - n + 1, n):
                yield [j for pair in pairs[i : i + n] for j in pair]
        else:
            heap = [(-len(q), i) for i, q in enumerate(queues)]
            heapq.heapify(heap)
            while len(heap) >= n:
                taken = [heapq.heappop(heap) for _ in range(n)]
                yield [j for _, i in taken for j in queues[i].pop()]
                for size, i in taken:
                    if size < -1:
                        heapq.heappush(heap, (size + 1, i))

    def __len__(self) -> int:
        counts = [len(g) // 2 for g in self.groups.values()]
        upper = sum(counts) // (self.size // 2)
        if self.official:
            return upper
        lo, hi = 0, upper
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sum(min(mid, c) for c in counts) >= mid * (self.size // 2):
                lo = mid
            else:
                hi = mid - 1
        return lo


def augment(
    x: Tensor,
    rng: np.random.RandomState,
    probs: tuple[float, float, float, float],
    generator: torch.Generator,
) -> Tensor:
    """CPU [1,T]. Keep upstream RNG order, including disabled negation and flip."""
    if x.ndim != 2 or x.size(0) != 1 or x.size(1) < 2 or x.device.type != "cpu":
        raise ValueError("Expected a CPU [1,T] signal")
    noise, warp, scale, crop = probs
    gates = torch.rand(6, generator=generator)
    a = x.detach().numpy().copy()
    n = x.size(1)
    if gates[0] < noise:
        a = a + rng.normal(0, 0.05, a.shape)
    if gates[2] < warp:
        knots = np.arange(6) * (n - 1) / 5
        values = rng.normal(1, 0.2, (150, 6))
        spline = CubicSpline(knots, values[rng.randint(150)])
        t = np.arange(n)
        clock = spline(t).cumsum()
        a = np.interp(t, clock / clock[-1] * (n - 1), a[0])[None]
    if gates[4] < scale:
        a = a * rng.normal(1, 0.1, (1, 1))
    if gates[5] < crop:
        fraction = rng.beta(0.5, 0.5)
        width = round(n * max(fraction, 1 - fraction))
        if width < n:
            start = rng.randint(n - width)
            a[:, :start] = 0
            a[:, start + width :] = 0
    return torch.as_tensor(a, dtype=torch.float32)


def views(batch: Tensor, cfg: TrainingConfig, seed: int) -> tuple[Tensor, Tensor]:
    """Use a different seed for each batch. Paper probabilities are assumptions."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    official = cfg.profile == "official"
    a = torch.stack(
        [augment(x, rng, (0.3, 0.2, 0.3, 0.5 if official else 0.0), g) for x in batch]
    )
    if not official:
        return a, a
    return a, torch.stack([augment(x, rng, (0.2, 0.1, 0.15, 0.25), g) for x in batch])


class Student(nn.Module):
    def __init__(self, cfg: TrainingConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ResNet1D()
        self.head = projection() if cfg.profile == "paper" else nn.Identity()

    def forward(
        self,
        raw: Tensor,
        ids: Tensor,
        y: Tensor,
        teacher: TFC | None,
        step: int,
        total: int,
        seed: int,
        *,
        mode: str = "original",
        mad_fallback: Tensor | None = None,
    ) -> Losses:
        device = self.encoder.dense.weight.device
        a, b = views(raw, self.cfg, seed)
        z = self.head(self.encoder(a.to(device))[0])
        p = z if a is b else self.encoder(b.to(device))[0]
        v = None if teacher is None else teacher.features(raw.to(device))
        return objective(
            z,
            p,
            ids.to(device),
            y.to(device),
            v,
            self.cfg,
            step,
            total,
            mode=mode,
            mad_fallback=mad_fallback,
        )


def train_step(
    student: Student,
    optimizer: torch.optim.Optimizer,
    raw: Tensor,
    ids: Tensor,
    y: Tensor,
    teacher: TFC | None,
    step: int,
    total: int,
    seed: int,
) -> Losses:
    student.train()
    optimizer.zero_grad(set_to_none=True)
    loss: Losses = student(raw, ids, y, teacher, step, total, seed)
    if not torch.isfinite(loss.total):
        raise FloatingPointError("Nonfinite objective")
    loss.total.backward()  # type: ignore[no-untyped-call]
    nn.utils.clip_grad_norm_(
        student.parameters(), float("inf"), error_if_nonfinite=True
    )
    optimizer.step()
    return Losses(
        loss.total.detach(), loss.morph.detach(), loss.phys.detach(), loss.alpha
    )
