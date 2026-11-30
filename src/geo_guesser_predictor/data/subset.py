"""Split the data into train, val and test, and save the chosen images to configs/subset.parquet."""

from pathlib import Path

import numpy as np
import pandas as pd
import splitkit
from huggingface_hub import hf_hub_download
from sklearn.neighbors import BallTree

REPO_ID = "osv5m/osv5m"
REVISION = "cff33609b56b54d8743b7ee7a416eb8433e9a681"
RAW_DIR = Path("data/raw")
SUBSET_PATH = Path("configs/subset.parquet")
COLUMNS = ["id", "latitude", "longitude", "country", "creator_id", "split", "unique_region"]

COUNTRIES = ["DE", "FR", "GB", "SE", "IT", "PL", "ES", "RO", "PT", "FI", "GR", "IE", "NO", "BY"]
SEED = 0
TRAIN_SIZE, TRAIN_CAP = 10_000, 2_000  # images per country, images per contributor in a country
HELD_OUT_SIZE, HELD_OUT_CAP = 1_000, 200  # the same for val and for test
MIN_DISTANCE_KM = 1.0
EARTH_RADIUS_KM = 6371.0088


def main():
    metadata = pd.concat([read_metadata("train.csv"), read_metadata("test.csv")])
    subset = select_subset(metadata)
    subset[COLUMNS].to_parquet(SUBSET_PATH, index=False)
    print(f"saved {len(subset)} images to {SUBSET_PATH}")
    print(subset.groupby(["country", "split"]).size().unstack())


def read_metadata(filename):
    """Read the columns we use from a metadata CSV, downloading it at the pinned revision."""
    path = hf_hub_download(
        REPO_ID, filename, repo_type="dataset", revision=REVISION, local_dir=RAW_DIR
    )

    return pd.read_csv(
        path,
        usecols=["id", "latitude", "longitude", "country", "creator_id", "unique_region"],
        dtype={"id": str, "country": str, "creator_id": str, "unique_region": str},
        keep_default_na=False,
    )


def select_subset(metadata):
    """Return the images of the subset, with a `split` column of train, val or test."""
    mask = metadata["country"].isin(COUNTRIES) & (metadata["creator_id"] != "")
    pool = metadata[mask].sort_values("id").reset_index(drop=True)
    result = splitkit.split(
        pool,
        {"train": 0.70, "val": 0.15, "test": 0.15},
        group_col="creator_id",
        label_col="country",
        strategy="annealing",
        seed=SEED,
        max_evals=300_000,
    )
    pool = result.assign_column(pool, "creator_id")
    splits = dict(tuple(pool.groupby("split")))

    rng = np.random.default_rng(SEED)
    test = sample_per_country(splits["test"], HELD_OUT_SIZE, HELD_OUT_CAP, rng)
    val = sample_per_country(far_from(splits["val"], test), HELD_OUT_SIZE, HELD_OUT_CAP, rng)
    held_out = pd.concat([val, test])
    train = sample_per_country(far_from(splits["train"], held_out), TRAIN_SIZE, TRAIN_CAP, rng)
    return pd.concat([train, held_out], ignore_index=True)


def sample_per_country(images, size, cap, rng):
    """Randomly pick up to `size` images per country and `cap` per contributor in a country."""
    samples = []
    for country in COUNTRIES:
        candidates = images[images["country"] == country]
        candidates = candidates.iloc[rng.permutation(len(candidates))]
        under_cap = candidates.groupby("creator_id").cumcount() < cap
        samples.append(candidates[under_cap].head(size))
    return pd.concat(samples)


def far_from(images, others):
    """Keep the images at least `MIN_DISTANCE_KM` away from all of `others`."""
    columns = ["latitude", "longitude"]
    tree = BallTree(np.radians(others[columns].to_numpy()), metric="haversine")
    nearby = tree.query_radius(
        np.radians(images[columns].to_numpy()),
        r=MIN_DISTANCE_KM / EARTH_RADIUS_KM,
        count_only=True,
    )
    return images[nearby == 0]


if __name__ == "__main__":
    main()
