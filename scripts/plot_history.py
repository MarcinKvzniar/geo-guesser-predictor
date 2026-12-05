"""Plot the training and validation loss and metrics of one run over the epochs, from its metrics.json.

    uv run python scripts/plot_history.py outputs/effnetv2s_336_a2_country/dev
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# title, training column, validation column
PANELS = [
    ("Loss", "train_loss", "val_loss"),
    ("Accuracy", "train_accuracy", "accuracy"),
    ("Macro-F1", None, "macro_f1"),
    ("Median error (km)", None, "median_km"),
]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="run folder with metrics.json")
    args = parser.parse_args()

    history = pd.DataFrame(
        json.loads((args.run / "metrics.json").read_text())["history"]
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, train_column, val_column) in zip(axes.flat, PANELS):
        if train_column in history:
            values = history[["epoch", train_column]].dropna()
            ax.plot(values["epoch"], values[train_column], "o-", label="train")
        if val_column in history:
            values = history[["epoch", val_column]].dropna()
            ax.plot(
                values["epoch"],
                values[val_column],
                "o-",
                color="tab:orange",
                label="validation",
            )
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend()

    figure.suptitle(str(args.run))
    figure.tight_layout()
    path = args.run / "history.png"
    figure.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
