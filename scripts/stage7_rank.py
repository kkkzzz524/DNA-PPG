"""Descriptive Spearman associations among 14 matched encoders."""

import pandas as pd

from scripts.stage7 import FAMILIES, OUT, ROOT
from scripts.stage7_plot import ORDER, TASKS


def main():
    models = ORDER[:14]
    df = pd.read_csv(ROOT / "summary.csv")
    scores = df.pivot(index="model", columns=["dataset", "task"], values="mean").loc[
        models, TASKS
    ]
    scores.columns = [f"{dataset}_{task}" for dataset, task in TASKS]
    scores.iloc[:, :4] *= -1
    tables = []
    for prefix, folder in FAMILIES.items():
        frame = pd.read_csv(OUT / folder / "geometry.csv").set_index("model")
        if prefix:
            frame.index = prefix + "-" + frame.index
        tables.append(frame)
    geometry = pd.concat(tables).loc[models, ["rank", "mean_cos", "pc1"]]
    geometry.to_csv(ROOT / "geometry.csv")
    combined = pd.concat([scores, geometry], axis=1)
    if combined.isna().any().any():
        raise ValueError("Incomplete matched data")
    rho = combined.corr(method="spearman")
    rho.to_csv(ROOT / "spearman.csv")
    print(rho.loc[["rank", "ppgbp_HR"]].round(3).to_string())


if __name__ == "__main__":
    main()
