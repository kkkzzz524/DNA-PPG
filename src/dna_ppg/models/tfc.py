"""Time and full-spectrum TF-C encoders for DNA-PPG."""

from pathlib import Path

import torch
from torch import Tensor, nn

from .backbones.resnet1d import FeatureMap


def projection() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 128)
    )


class Branch(FeatureMap):
    def forward(self, x: Tensor) -> Tensor:
        return self.maps(x)


class TFC(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.resnet_encoder_t = Branch()
        self.projector_t = projection()
        self.resnet_encoder_f = Branch()
        self.projector_f = projection()

    def forward(self, x: Tensor, freq: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        t = self.resnet_encoder_t(x).mean(-1)
        f = self.resnet_encoder_f(freq).mean(-1)
        return t, self.projector_t(t), f, self.projector_f(f)

    @torch.no_grad()
    def features(self, x: Tensor) -> Tensor:
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("TF-C teacher must be frozen in eval mode")
        signal = x.float()
        _, zt, _, zf = self(signal, torch.fft.fft(signal, dim=-1).abs())
        return torch.cat([zt, zf], dim=1)


def load_teacher(path: Path, device: str = "cpu") -> TFC:
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state.get("model", state)
    net = TFC()
    net.load_state_dict(
        {k.removeprefix("module."): v for k, v in weights.items()}, strict=True
    )
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Nonfinite teacher checkpoint")
    return net.eval().requires_grad_(False).to(device)
