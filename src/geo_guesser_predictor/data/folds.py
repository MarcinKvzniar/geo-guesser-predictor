"""Make the 5x2 cross-validation folds of the cv pool and save them to configs/folds.parquet.

Run from the repository root:

    uv run python -m geo_guesser_predictor.data.folds
"""

from pathlib import Path

import pandas as pd
import splitkit

from geo_guesser_predictor.data.subset import SUBSET_PATH, far_from

FOLDS_PATH = Path("configs/folds.parquet")
REPEATS = 5


def main():
    folds = make_folds(pd.read_parquet(SUBSET_PATH))
    folds.to_parquet(FOLDS_PATH, index=False)
    print(f"saved folds of {len(folds)} images to {FOLDS_PATH}")


def make_folds(subset):
    """Put every cv image in fold 0 or 1 in each repeat, keeping each contributor in one fold."""
    pool = subset[subset["split"] == "cv"].sort_values("id").reset_index(drop=True)
    folds = pool[["id"]].copy()
    for repeat in range(REPEATS):
        result = splitkit.split(
            pool,
            {"0": 0.5, "1": 0.5},
            group_col="creator_id",
            label_col="country",
            strategy="annealing",
            seed=repeat,
            max_evals=300_000,
        )
        fold = result.assign_column(pool, "creator_id")["split"].astype(int)
        folds[f"repeat{repeat}"] = fold
    return folds


def cv_runs(subset, folds):
    """Return a list of (repeat, fold, train, evaluation) for the 10 runs of 5x2 CV."""
    pool = subset[subset["split"] == "cv"].merge(folds, on="id", validate="one_to_one")
    runs = []
    for repeat in range(REPEATS):
        for fold in (0, 1):
            column = f"repeat{repeat}"
            evaluation = pool[pool[column] == fold]
            other_half = pool[pool[column] != fold]
            # drop train images within 1 km of the evaluation images to avoid potential leakage
            train = far_from(other_half, evaluation)
            runs.append((repeat, fold, train, evaluation))
    return runs


if __name__ == "__main__":
    main()
