"""Predict the country and coordinates of one image.

    uv run python scripts/predict.py outputs/effnetv2s_336_a2_country/dev/model.pt test.png
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from timm.data import resolve_model_data_config

from geo_guesser_predictor.data.dataset import make_transform
from geo_guesser_predictor.data.subset import COUNTRIES
from geo_guesser_predictor.models.model import GeoModel


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "model", type=Path, help="model.pt saved by train.py --save-weights"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--top", type=int, default=3, help="countries to show")
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu")
    config = checkpoint["config"]
    model = GeoModel(
        config["model"]["encoder"],
        config["task"],
        config["image_size"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    data_config = resolve_model_data_config(model.encoder)
    transform = make_transform(
        config["image_size"], data_config["mean"], data_config["std"]
    )
    with Image.open(args.image) as image:
        images = transform(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        logits, coordinates = model(images)

    if logits is not None:
        probabilities = logits.softmax(dim=1)[0]
        for index in probabilities.argsort(descending=True)[: args.top].tolist():
            print(f"{COUNTRIES[index]}  {probabilities[index]:.3f}")
    if coordinates is not None:
        latitude, longitude = coordinates[0].tolist()
        latitude = min(max(latitude, -90), 90)
        longitude = (longitude + 180) % 360 - 180
        print(f"latitude {latitude:.4f}, longitude {longitude:.4f}")


if __name__ == "__main__":
    main()
