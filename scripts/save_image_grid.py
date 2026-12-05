"""Save grids of development images.

    uv run python scripts/save_image_grid.py                # 48 random images of each country
    uv run python scripts/save_image_grid.py --country PL   # every image of one country
"""

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from geo_guesser_predictor.data.dataset import IMAGE_DIR
from geo_guesser_predictor.data.subset import COUNTRIES, SUBSET_PATH

OUTPUT_DIR = Path("outputs/image_grids")
IMAGES_PER_GRID = 48
COLUMNS = 6
WIDTH = 400
HEIGHT = 260
LABEL_HEIGHT = 20


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--country", choices=COUNTRIES)
    parser.add_argument(
        "--split", choices=("tune_train", "tune_val"), default="tune_train"
    )
    args = parser.parse_args()

    subset = pd.read_parquet(SUBSET_PATH)
    images = subset[subset["split"] == args.split]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.country is None:
        for country in COUNTRIES:
            ids = images[images["country"] == country]["id"]
            ids = ids.sample(IMAGES_PER_GRID, random_state=0).tolist()
            save_grid(ids, OUTPUT_DIR / f"{args.split}_{country}.jpg")
    else:
        ids = images[images["country"] == args.country]["id"].tolist()
        for start in range(0, len(ids), IMAGES_PER_GRID):
            number = start // IMAGES_PER_GRID
            path = OUTPUT_DIR / f"{args.split}_{args.country}_{number:02d}.jpg"
            save_grid(ids[start : start + IMAGES_PER_GRID], path)


def save_grid(ids, path):
    """Save the images in a grid, each with its id below it."""
    rows = math.ceil(len(ids) / COLUMNS)
    grid = Image.new("RGB", (COLUMNS * WIDTH, rows * (HEIGHT + LABEL_HEIGHT)), "white")
    draw = ImageDraw.Draw(grid)
    for i, image_id in enumerate(ids):
        x = (i % COLUMNS) * WIDTH
        y = (i // COLUMNS) * (HEIGHT + LABEL_HEIGHT)
        with Image.open(IMAGE_DIR / f"{image_id}.jpg") as image:
            grid.paste(image.convert("RGB").resize((WIDTH, HEIGHT)), (x, y))
        draw.text((x + 4, y + HEIGHT + 4), image_id, fill="black")
    grid.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
