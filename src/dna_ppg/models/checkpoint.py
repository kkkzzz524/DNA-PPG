"""Strict loading for the published DNA-PPG encoder."""

import hashlib
from io import BytesIO
from pathlib import Path

import torch

from .backbones.resnet1d import ResNet1D


def load_pretrained(path: Path, *, sha256: str, device: str = "cpu") -> ResNet1D:
    """Verify the pinned bytes and return a frozen encoder in evaluation mode."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256.lower():
        raise ValueError("Checkpoint hash mismatch")
    weights = torch.load(BytesIO(data), map_location="cpu", weights_only=True)["model"]
    model = ResNet1D()
    model.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return model.requires_grad_(False).eval().to(device)
