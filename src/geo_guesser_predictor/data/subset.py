"""Split the data into cv, tune_train and tune_val, and save it to configs/subset.parquet."""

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
COLUMNS = [
    "id",
    "latitude",
    "longitude",
    "country",
    "creator_id",
    "split",
    "unique_region",
]

COUNTRIES = [
    "DE",
    "FR",
    "GB",
    "SE",
    "IT",
    "PL",
    "ES",
    "RO",
    "PT",
    "FI",
    "GR",
    "IE",
    "NO",
    "BY",
]
SEED = 0
CV_SIZE, CV_CAP = (
    10_000,
    2_000,
)  # images per country, images per contributor in a country
TUNE_SIZE, TUNE_CAP = 1_000, 200  # the same for tune_train and for tune_val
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
        usecols=[
            "id",
            "latitude",
            "longitude",
            "country",
            "creator_id",
            "unique_region",
        ],
        dtype={"id": str, "country": str, "creator_id": str, "unique_region": str},
        keep_default_na=False,
    )


def select_subset(metadata):
    """Return the images of the subset, with a `split` column of cv, tune_train or tune_val."""
    mask = metadata["country"].isin(COUNTRIES) & (metadata["creator_id"] != "")
    pool = metadata[mask].sort_values("id").reset_index(drop=True)
    result = splitkit.split(
        pool,
        {"cv": 0.70, "tune_val": 0.15, "tune_train": 0.15},
        group_col="creator_id",
        label_col="country",
        strategy="annealing",
        seed=SEED,
        max_evals=300_000,
    )
    pool = result.assign_column(pool, "creator_id")
    splits = dict(tuple(pool.groupby("split")))

    rng = np.random.default_rng(SEED)
    tune_train = sample_per_country(splits["tune_train"], TUNE_SIZE, TUNE_CAP, rng)
    tune_val = sample_per_country(
        far_from(splits["tune_val"], tune_train), TUNE_SIZE, TUNE_CAP, rng
    )
    tune = pd.concat([tune_val, tune_train])
    cv = sample_per_country(far_from(splits["cv"], tune), CV_SIZE, CV_CAP, rng)
    return pd.concat([cv, tune], ignore_index=True)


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
