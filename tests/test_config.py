from pathlib import Path

import pytest
from pydantic import ValidationError

from dna_ppg.config import TrainingConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name, epochs", [("paper", 10), ("official", 50)])
def test_profiles(name, epochs):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    assert cfg.epochs == epochs
    assert cfg.batch_size == 256
    assert cfg.phys_max == 0.7
    with pytest.raises(ValidationError):
        TrainingConfig.model_validate({**cfg.model_dump(), "ramp_fraction": 0})
