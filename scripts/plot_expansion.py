"""Compare 5B and 5C against the same controls."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.expand_vital import DEST, OUT


def main():
    g = pd.concat([pd.read_csv(p / "geometry.csv") for p in (OUT, DEST)]).set_index(
        "model"
    )
    table = pd.read_csv(DEST / "summary.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), layout="constrained")
    order = ["random", "official", "5B", "5C"]
    for ax, key in zip(axes, ["rank", "SBP", "DBP", "HR"], strict=True):
        series = (
            g["rank"]
            if key == "rank"
            else table[table.target == key].set_index("model").mae
        )
        bars = ax.bar(
            order, series.loc[order], color=["#94a4b8", "#24406a", "#cf8626", "#008577"]
        )
        ax.bar_label(bars, fmt="%.2f")
        ax.margins(y=0.18)
        ax.set_title(
            "Effective rank"
            if key == "rank"
            else key + " MAE (" + ("bpm" if key == "HR" else "mmHg") + ")"
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("VitalDB  /  100,468 to 200,673 segments", fontsize=16)
    fig.savefig(DEST / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
