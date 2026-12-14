"""Recheck frozen teacher, student export and pilot curves."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from dna_ppg.models import load_pretrained
from dna_ppg.models.tfc import load_teacher
from scripts.train_dna import DEST, teacher_path
from scripts.train_teacher import DATA, DEVICE, OUT, digest, split, validate


@torch.no_grad()
def main():
    teacher = load_teacher(teacher_path(), DEVICE)
    x, tr, val = split(DATA)
    config = json.loads((OUT / "calibrated.json").read_text())
    loss, recall = validate(teacher, x, val, config["batch"])
    np.testing.assert_allclose(
        [loss, recall], [config["val_loss"], config["recall"]], rtol=1e-5
    )
    history = json.loads((OUT / "history.json").read_text())
    logs = json.loads((DEST / "history.json").read_text())
    path = DEST / "encoder.pt"
    checksum = digest(path)
    encoder = load_pretrained(path, sha256=checksum, device=DEVICE)
    state = torch.load(DEST / "last.pt", map_location="cpu", weights_only=True)
    if state["meta"]["teacher"] != config["sha256"] or state["logs"] != logs:
        raise ValueError("Run mismatch")
    for name, t in encoder.state_dict().items():
        torch.testing.assert_close(
            t.cpu(), state["model"]["encoder." + name], atol=0, rtol=0
        )
    stats = {
        "teacher_recall": recall,
        "teacher_loss": loss,
        "encoder_sha256": checksum,
        "student_steps": state["meta"]["steps"],
        "train": len(tr),
        "val": len(val),
    }
    from pathlib import Path

    lock = json.loads(Path("reference.json").read_text())
    published = load_pretrained(
        Path("checkpoints/dna_ppg.pt"), sha256=lock["sha256"], device=DEVICE
    )
    for name, model in [
        ("published", published.extract_features),
        ("teacher", teacher.features),
        ("student", encoder.extract_features),
    ]:
        z = torch.cat([model(chunk.to(DEVICE)) for chunk in x[val].split(64)])
        if not torch.isfinite(z).all() or z.std(0).mean() <= 0:
            raise ValueError("Degenerate embeddings")
        power = torch.linalg.svdvals((z - z.mean(0)).cpu().double()).square()
        prob = power / power.sum()
        stats[name + "_effective_rank"] = float(
            torch.exp(-torch.special.xlogy(prob, prob).sum())
        )
        sim = F.normalize(z) @ F.normalize(z).T
        vals = sim[torch.triu_indices(len(z), len(z), 1).unbind()]
        stats[name + "_similarity"] = float(vals.mean())
        stats[name + "_above_threshold"] = float((vals > 0.5).float().mean())
    print(stats)
    (DEST / "audit.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    epochs = [r["epoch"] for r in history]
    ax[0].plot(epochs, [r["val"] for r in history], color="#154966", label="Validation")
    ax[0].scatter(epochs[-1], loss, color="#c04b26", label="BN calibrated")
    ax[1].plot(
        epochs, [100 * r["recall"] for r in history], color="#154966", label="Top-1"
    )
    ax[1].axhline(100 / config["batch"], color="gray", ls="--", label="Chance")
    ax[1].scatter(epochs[-1], 100 * recall, color="#c04b26", label="BN calibrated")
    rows = np.array([r["loss_morph_phys_alpha"] for r in logs])
    for j, (name, color) in enumerate(
        zip(["Joint", "Morph", "Phys"], ["#154966", "#0a8677", "#c04b26"], strict=True)
    ):
        ax[2].plot(np.arange(1, len(rows) + 1), rows[:, j], label=name, color=color)
    for a, title in zip(
        ax,
        [
            "TF-C validation loss",
            "Time to frequency retrieval (%)",
            "DNA-PPG training loss",
        ],
        strict=True,
    ):
        a.set(title=title, xlabel="Epoch")
        a.spines[["right", "top"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    for ext in ["png", "svg"]:
        fig.savefig(DEST / f"training.{ext}", dpi=180)


if __name__ == "__main__":
    main()
