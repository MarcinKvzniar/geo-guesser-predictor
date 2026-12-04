"""Print tables of finished runs.

    uv run python scripts/results.py               # every experiment in outputs/
    uv run python scripts/results.py deit3s        # only experiments whose name contains "deit3s"

dev: metrics after the last epoch, the epoch with the best Macro-F1 and the training accuracy.
cv: mean and standard deviation over the finished runs (10 when complete).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["accuracy", "macro_f1", "median_km", "acc_500km", "geoscore"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", nargs="?", default="")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    # search proper folder
    pattern = "*"
    if args.name:
        pattern = f"*{args.name}*"

    dev_rows = []
    for path in sorted(args.outputs.glob(f"{pattern}/dev/metrics.json")):
        experiment = path.parent.parent.name
        dev_rows.append(dev_row(experiment, json.loads(path.read_text())))
    cv_rows = []
    for cv_dir in sorted(args.outputs.glob(f"{pattern}/cv")):
        runs = [
            json.loads(p.read_text()) for p in sorted(cv_dir.glob("*/metrics.json"))
        ]
        if runs:
            cv_rows.append(cv_row(cv_dir.parent.name, runs))

    pd.set_option("display.width", 200)
    if dev_rows:
        print("dev (tune_train -> tune_val)\n")
        print(pd.DataFrame(dev_rows).round(3).to_string(index=False), "\n")
    if cv_rows:
        print("cv (mean +/- std over runs)\n")
        print(pd.DataFrame(cv_rows).to_string(index=False))
    if not dev_rows and not cv_rows:
        print(f"no finished runs in {args.outputs}")


def dev_row(experiment, metrics):
    """Return one table row for a dev run."""
    history = pd.DataFrame(metrics["history"])
    best = history.loc[history["macro_f1"].idxmax()]
    row = {"experiment": experiment, "epochs": len(history)}
    row.update({name: metrics[name] for name in METRICS})
    row["train_accuracy"] = metrics.get("train_accuracy")
    row["best_epoch"] = int(best["epoch"])
    row["best_macro_f1"] = best["macro_f1"]
    return row


def cv_row(experiment, runs):
    """Return one table row with the mean +/- std of the cv runs of one experiment."""
    row = {"experiment": experiment, "runs": len(runs)}
    for name in METRICS:
        values = pd.Series([run[name] for run in runs])
        row[name] = f"{values.mean():.3f} +/- {values.std():.3f}"
    return row


if __name__ == "__main__":
    main()
