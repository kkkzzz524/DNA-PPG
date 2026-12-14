"""Compare the installed package against the pinned, unmodified upstream source."""

import json
import runpy
import subprocess
from pathlib import Path

import torch

from dna_ppg.models import load_pretrained

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/DNA-PPG"
PATH = ROOT / "checkpoints/dna_ppg.pt"


def capture(model, x):
    layers = {}

    def hook(index):
        def save(module, inputs, result):
            layers[f"block_{index}"] = result.clone()

        return save

    handles = [
        block.register_forward_hook(hook(i))
        for i, block in enumerate(model.basicblock_list)
    ]
    try:
        layers["dense"], layers["pooled"] = model(x)
    finally:
        for handle in handles:
            handle.remove()
    return layers


@torch.inference_mode()
def main():
    lock = json.loads((ROOT / "reference.json").read_text("utf8"))
    source = "models/resnet.py"
    subprocess.run(
        ["git", "-C", str(REF), "diff", "--exit-code", lock["revision"], "--", source],
        check=True,
    )
    cls = runpy.run_path(str(REF / source))["ResNet1D"]
    current = load_pretrained(PATH, sha256=lock["sha256"])
    official = cls(
        in_channels=1,
        base_filters=32,
        kernel_size=3,
        stride=2,
        groups=1,
        n_block=18,
        n_classes=512,
    )
    official.load_state_dict(
        torch.load(PATH, map_location="cpu", weights_only=True)["model"], strict=True
    )
    official.eval()
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    inputs = {
        "random": torch.randn(4, 1, 1250),
        "negative": -torch.rand(1, 1, 1249),
        "zero": torch.zeros(1, 1, 1250),
        "odd": torch.randn(2, 1, 1251),
    }
    report = {**lock, "torch": torch.__version__, "seed": 42, "cases": []}
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        current.to(device)
        official.to(device)
        for name, signal in inputs.items():
            x = signal.to(device)
            expected = capture(official, x)
            actual = capture(current, x)
            errors = {}
            for key, target in expected.items():
                torch.testing.assert_close(
                    actual[key],
                    target,
                    atol=1e-6,
                    rtol=1e-5,
                    msg=f"{device}/{name}/{key}",
                )
                errors[key] = (actual[key] - target).abs().max().item()
            print(device, name, len(errors), max(errors.values()))
            report["cases"].append(
                {
                    "device": device,
                    "name": name,
                    "shape": list(x.shape),
                    "max_abs": errors,
                }
            )
    dest = ROOT / "outputs/resnet_comparison.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
