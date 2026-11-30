"""Download the subset's images into data/images/."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from remotezip import RemoteZip
from tqdm import tqdm

REPO_ID = "osv5m/osv5m"
REVISION = "cff33609b56b54d8743b7ee7a416eb8433e9a681"
SUBSET_PATH = Path("configs/subset.parquet")
IMAGE_DIR = Path("data/images")
TRAIN_SHARDS = [f"images/train/{i:02d}.zip" for i in range(98)]
TEST_SHARDS = [f"images/test/{i:02d}.zip" for i in range(5)]
WORKERS = 64


def main():
    image_ids = set(pd.read_parquet(SUBSET_PATH, columns=["id"])["id"])
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    wanted = image_ids - downloaded_ids()
    print(
        f"{len(image_ids) - len(wanted)} of {len(image_ids)} images are already downloaded"
    )

    if wanted:
        shards = TRAIN_SHARDS + TEST_SHARDS
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = pool.map(lambda shard: download_from_shard(shard, wanted), shards)
            list(tqdm(jobs, total=len(shards), desc="Shards"))

    missing = image_ids - downloaded_ids()
    if missing:
        raise RuntimeError(f"{len(missing)} images were not found in the shards")


def download_from_shard(shard, wanted):
    """Save the images of one shard that are in `wanted`."""
    resolve_url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{shard}"
    )
    with RemoteZip(requests.head(resolve_url).headers["location"]) as archive:
        for name in archive.namelist():
            image_id = Path(name).stem
            if image_id in wanted:
                partial_file = IMAGE_DIR / f"{image_id}.part"
                partial_file.write_bytes(archive.read(name))
                partial_file.rename(IMAGE_DIR / f"{image_id}.jpg")


def downloaded_ids():
    return {path.stem for path in IMAGE_DIR.glob("*.jpg")}


if __name__ == "__main__":
    main()
