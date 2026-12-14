"""DNA-PPG Base. Module names match the published checkpoint."""

from typing import cast

from torch import Tensor, nn
from torch.nn import functional as F


class SameConv(nn.Module):
    """Three-tap convolution with right-biased SAME padding."""

    def __init__(self, inputs: int, outputs: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 3, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        # Even lengths at stride two need only one trailing zero.
        left = int(self.conv.stride[0] == 1 or x.size(-1) % 2 == 1)
        return cast(Tensor, self.conv(F.pad(x, (left, 1))))


class ResidualBlock(nn.Module):
    def __init__(self, index: int, inputs: int, outputs: int) -> None:
        super().__init__()
        self.first = index == 0
        self.reduce = bool(index % 2)
        self.margin = (outputs - inputs) // 2
        # First BN is serialized even though block zero skips preactivation.
        self.bn1 = nn.BatchNorm1d(inputs)
        self.conv1 = SameConv(inputs, outputs, 2 if self.reduce else 1)
        self.bn2 = nn.BatchNorm1d(outputs)
        self.conv2 = SameConv(outputs, outputs)

    def activate(self, x: Tensor) -> Tensor:
        return F.dropout(F.relu(x), p=0.5, training=self.training)

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.first else self.activate(self.bn1(x))
        residual = self.conv2(self.activate(self.bn2(self.conv1(residual))))
        if self.reduce:
            # Explicit zero matters for negative odd-length inputs.
            x = F.max_pool1d(F.pad(x, (0, 1)), 2)
        if self.margin:
            x = F.pad(x, (0, 0, self.margin, self.margin))
        return cast(Tensor, x + residual)


class FeatureMap(nn.Module):
    """Shared architecture before global pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.first_block_conv = SameConv(1, 32)
        self.first_block_bn = nn.BatchNorm1d(32)
        widths = [32] + [32 << (i // 4) for i in range(18)]
        self.basicblock_list = nn.Sequential(
            *(ResidualBlock(i, widths[i], widths[i + 1]) for i in range(18))
        )
        self.final_bn = nn.BatchNorm1d(512)

    def maps(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.size(1) != 1 or x.size(-1) == 0:
            raise ValueError("Expected [B, 1, T] with T > 0")
        stem = F.relu(self.first_block_bn(self.first_block_conv(x)))
        return F.relu(self.final_bn(self.basicblock_list(stem)))


class ResNet1D(FeatureMap):
    """Return dense and pooled features of shape [B, 512]."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(512, 512)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pooled = super().maps(x).mean(dim=-1)
        return self.dense(pooled), pooled

    def extract_features(self, x: Tensor) -> Tensor:
        """Return the first output used in upstream downstream evaluation."""
        return cast(Tensor, self(x)[0])
