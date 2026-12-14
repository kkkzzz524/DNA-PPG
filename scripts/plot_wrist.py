"""Plot only complete wrist evaluations, with between-split variability."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.wrist_data import DEST


def main():
    order = ["random", "official", "5B", "5C"]
    tasks = [("wesad", "valence"), ("wesad", "arousal"), ("ecsmp", "TMD")]
    if (DEST / "dalia/summary.csv").exists():
        tasks.append(("dalia", "HR"))
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(3.3 * len(tasks), 3.8), layout="constrained"
    )
    for ax, (dataset, key) in zip(axes, tasks, strict=True):
        df = pd.read_csv(DEST / dataset / "summary.csv")
        data = df[df.task == key].set_index("model").loc[order]
        ax.errorbar(
            order, data["mean"], yerr=data["std"], fmt="o", capsize=4, color="#08746c"
        )
        if key != "HR":
            ax.axhline(0.5, color="#8799a7", ls="--")
            ax.set_ylim(0.2, 0.8)
            ax.set_ylabel("AUROC")
        else:
            ax.set_ylabel("MAE (bpm)")
            ax.margins(y=0.35)
        ax.set_title(dataset.upper() + "  /  " + key)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Wrist PPG  |  Mean and SD over three grouped splits")
    fig.savefig(DEST / "wrist.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
