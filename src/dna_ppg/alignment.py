"""Dual neighborhood targets and cross-entropies, paper Eqs. 1–8."""

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import TrainingConfig


def similarity(z: Tensor) -> Tensor:
    if z.ndim != 2 or len(z) < 2:
        raise ValueError("Expected [B,D], B >= 2")
    v = F.normalize(z, dim=1)
    return v @ v.T


def log_prob(z: Tensor, tau: float, include_self: bool = False) -> Tensor:
    if tau <= 0:
        raise ValueError("Temperature must be positive")
    scores = similarity(z) / tau
    if include_self:
        return scores.log_softmax(1)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    return scores.masked_fill(eye, -torch.inf).log_softmax(1).masked_fill(eye, 0)


@torch.no_grad()
def tf_soft(v: Tensor, threshold: float = 0.5, beta: float = 0.05) -> Tensor:
    sim = similarity(v)
    return torch.where(sim > threshold, beta * sim, 0.0).fill_diagonal_(0)


@torch.no_grad()
def morph_target(ids: Tensor, v: Tensor | None, cfg: TrainingConfig) -> Tensor:
    if ids.ndim != 1 or (v is not None and len(ids) != len(v)):
        raise ValueError("Expected one subject ID per embedding")
    pos = (ids[:, None] == ids[None, :]).fill_diagonal_(False)
    counts = pos.sum(1)
    if (counts == 0).any() or (cfg.profile == "paper" and (counts != 1).any()):
        raise ValueError("Invalid positive pair counts")
    w = (
        pos.float()
        if v is None
        else tf_soft(v, cfg.threshold, cfg.beta).masked_fill(pos, 1)
    )
    return w / (w.sum(1, keepdim=True) + (1e-12 if cfg.profile == "official" else 0))


def info_nce(z: Tensor, ids: Tensor, tau: float = 0.1) -> Tensor:
    pos = (ids[:, None] == ids[None, :]).fill_diagonal_(False)
    if ids.shape != (len(z),) or not (pos.sum(1) == 1).all():
        raise ValueError("InfoNCE requires one positive per anchor")
    return -log_prob(z, tau)[pos].mean()


@torch.no_grad()
def training_scales(y: Tensor) -> Tensor:
    """Population SD of valid training labels only, ordered MBP, HR, SpO2."""
    if y.ndim != 2 or y.size(1) != 5 or not y.is_floating_point():
        raise ValueError("Expected floating point [N,5] labels")
    scales = []
    for k in (1, 3, 4):
        col = y[:, k].double()
        valid = col[torch.isfinite(col) & (col != -1)]
        s = valid.std(correction=0) if len(valid) else col.new_zeros(())
        # Constant or absent columns have no observable spread.
        scales.append(torch.where(s > 1e-6, s, torch.ones_like(s)))
    return torch.stack(scales)


@torch.no_grad()
def phys_target(
    y: Tensor,
    cfg: TrainingConfig,
    *,
    mode: str = "original",
    spo_scale: float | None = None,
    mad_fallback: Tensor | None = None,
) -> Tensor:
    """[DBP, MBP, SBP, HR, SpO2]. NaN and -1 mark missing values."""
    if y.ndim != 2 or y.size(1) != 5 or len(y) < 2:
        raise ValueError("Expected [B,5] physiological labels")
    if mad_fallback is not None and mode != "normalized":
        raise ValueError("MAD fallback requires normalized mode")
    x = y[:, [1, 3, 4]]
    if mode == "normalized":
        if not x.is_floating_point():
            raise ValueError("Expected floating point labels")
        x = x.double()
    valid = torch.isfinite(x) & (x != -1)
    if not valid.any(1).all():
        raise ValueError("Filter all-missing subjects before sampling")
    official = cfg.profile == "official"

    def median(a: Tensor) -> Tensor:
        if official:
            return torch.nanmedian(a, dim=0).values
        return torch.nanquantile(a, 0.5, dim=0)

    masked = x.masked_fill(~valid, torch.nan)
    centered = masked - median(masked)
    scale = median(centered.abs()) * (1.4826 if official else 1.0)
    if mode == "normalized":
        if spo_scale is not None:
            raise ValueError("Use mad_fallback for normalized mode")
        if mad_fallback is not None:
            replacements = mad_fallback.to(x)
            if (
                replacements.shape != (3,)
                or not (torch.isfinite(replacements) & (replacements > 0)).all()
            ):
                raise ValueError("Invalid training scales")
            scale = torch.where(scale > 1e-6, scale, replacements)
        standardized = (centered / scale.clamp_min(1e-6)).masked_fill(~valid, 0)
        absent = (~valid).double()
        # Eq. 7 in log space. Preserve the four missing-label cases.
        distance = (
            (standardized[:, None] - standardized[None]).square()
            + absent[:, None]
            + absent[None]
        ).mean(-1)
        logits = -distance / (2 * cfg.gamma**2)
        return logits.fill_diagonal_(-torch.inf).softmax(1).to(y.dtype)
    if mode not in ("original", "stable", "adaptive") or (
        mode != "original" and (not official or spo_scale is not None)
    ):
        raise ValueError("Incompatible physiological mode")
    if spo_scale is not None:
        if not math.isfinite(spo_scale) or spo_scale <= 0:
            raise ValueError("Invalid SpO2 fallback scale")
        scale[2] = torch.where(scale[2] == 0, spo_scale, scale[2])
    z = (centered / scale.clamp_min(1e-6)).masked_fill(~valid, 0)
    # Missing dimensions have mean zero and unit variance.
    missing = (~valid).to(z.dtype)
    if mode == "adaptive":
        # Downweight dimensions whose robust spread is small compared to RMS spread.
        variance = (masked - masked.nanmean(0)).square().nanmean(0)
        reliability = (
            (scale.square() / variance.clamp_min(1e-12)).nan_to_num(0.0).clamp(0, 1)
        )
        weights = reliability / reliability.sum().clamp_min(1e-12)
        cost = (z[:, None] - z[None]).square() + missing[:, None] + missing[None]
        weighted = (cost * weights).sum(-1)
        return (
            (-weighted / (2 * cfg.gamma**2 + 1e-12))
            .fill_diagonal_(-torch.inf)
            .softmax(1)
        )
    distance = (
        (z[:, None] - z[None, :]).square() + missing[:, None] + missing[None, :]
    ).mean(-1)
    if official:
        # Match the four separate FP32 reductions in losses.py.
        present = 1 - missing
        left, right = present[:, None], present[None, :]
        total = ((z[:, None] - z[None, :]).square() * left * right).sum(-1)
        total += (left * missing[None, :] * (z[:, None].square() + 1)).sum(-1)
        total += (missing[:, None] * right * (z[None, :].square() + 1)).sum(-1)
        total += (2 * missing[:, None] * missing[None, :]).sum(-1)
        distance = total / z.size(1)
    scores = -distance / (2 * cfg.gamma**2 + (1e-12 if official else 0))
    scores.fill_diagonal_(-torch.inf)
    if not official:
        return scores.softmax(1)
    w = scores.exp()
    result = w / (w.sum(1, keepdim=True) + 1e-12)
    if mode == "stable":
        # Recompute only underflowed rows in FP64 before softmax.
        rows = result.sum(1) == 0
        precise = (centered.double() / scale.double().clamp_min(1e-6)).masked_fill(
            ~valid, 0
        )
        dist = (
            (precise[rows, None] - precise[None]).square()
            + missing[rows, None]
            + missing[None]
        ).mean(-1)
        logits = -dist / (2 * cfg.gamma**2 + 1e-12)
        logits.masked_fill_(
            torch.eye(len(y), device=y.device, dtype=torch.bool)[rows], -torch.inf
        )
        result[rows] = logits.softmax(1).to(result.dtype)
    return result


def weight(step: int, total: int, cfg: TrainingConfig) -> float:
    if not 0 <= step < total:
        raise ValueError("Expected zero-based step within training")
    if cfg.phys_schedule == "cosine":
        t = min(step / max(1, int(total * cfg.ramp_fraction)), 1.0)
        return cfg.phys_max * (1 - math.cos(math.pi * t)) / 2
    return cfg.phys_max * min(1.0, step / max(1, (total - 1) * cfg.ramp_fraction))


class Losses(NamedTuple):
    total: Tensor
    morph: Tensor
    phys: Tensor
    alpha: float


def objective(
    z: Tensor,
    phys_z: Tensor,
    ids: Tensor,
    y: Tensor,
    v: Tensor | None,
    cfg: TrainingConfig,
    step: int,
    total: int,
    *,
    mode: str = "original",
    spo_scale: float | None = None,
    mad_fallback: Tensor | None = None,
) -> Losses:
    if len(y) != len(z) or len(ids) != len(z) or z.shape != phys_z.shape:
        raise ValueError("Batch mismatch")
    target = morph_target(ids, v, cfg)
    official = cfg.profile == "official"
    if official:
        scores = similarity(z) / cfg.temperature_morph
        logits = (scores.fill_diagonal_(-torch.inf).softmax(1) + 1e-12).log()
    else:
        logits = log_prob(z, cfg.temperature_morph)
    morph = -(target * logits).sum(1).mean()
    p = phys_target(y, cfg, mode=mode, spo_scale=spo_scale, mad_fallback=mad_fallback)
    keep = p.sum(1) > 0
    if not keep.any():
        raise ValueError("No physiological neighbors")
    phys = -(p * log_prob(phys_z, cfg.temperature_phys, official)).sum(1)[keep].mean()
    alpha = weight(step, total, cfg)
    return Losses((1 - alpha) * morph + alpha * phys, morph, phys, alpha)
