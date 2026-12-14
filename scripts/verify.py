"""Run from the project environment. No upstream Python code is imported."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "DNA-PPG"
lock = json.loads((ROOT / "reference.json").read_text("utf-8"))
revision = subprocess.check_output(
    ["git", "-C", str(REF), "rev-parse", "HEAD"], text=True
).strip()
if revision != lock["revision"]:
    raise RuntimeError("Upstream revision mismatch")
path = ROOT / "checkpoints" / "dna_ppg.pt"
if hashlib.sha256(path.read_bytes()).hexdigest() != lock["sha256"]:
    raise RuntimeError("Checkpoint hash mismatch")
state = torch.load(path, map_location="cpu", weights_only=True)
if not isinstance(state, dict) or not state:
    raise ValueError("Unexpected checkpoint")
weights = state["model"]
if len(weights) != 266 or not all(torch.isfinite(t).all() for t in weights.values()):
    raise ValueError("Invalid model tensors")
print(revision, len(weights), "finite tensors")
print(torch.__version__, torchvision.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
x = torch.ones(2, 1, 1250, device="cuda", requires_grad=True)
x.square().sum().backward()
torch.testing.assert_close(x.grad, 2 * x)
print("CUDA forward and backward passed")
