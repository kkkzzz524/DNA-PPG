"""Validated training parameters for comparing paper and upstream defaults."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    profile: Literal["paper", "official"] = "paper"
    threshold: float = Field(default=0.5, ge=0, le=1)
    beta: float = Field(default=0.05, ge=0)
    gamma: PositiveFloat = 1.0
    epochs: PositiveInt
    batch_size: PositiveInt
    temperature_morph: PositiveFloat
    temperature_phys: PositiveFloat
    phys_max: float = Field(ge=0, le=1)
    phys_schedule: Literal["linear", "cosine"]
    ramp_fraction: float = Field(gt=0, le=1)


def load_config(path: Path) -> TrainingConfig:
    return TrainingConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
