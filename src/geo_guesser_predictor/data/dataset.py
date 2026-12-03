from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from geo_guesser_predictor.data.subset import COUNTRIES

IMAGE_DIR = Path("data/images")


class GeoDataset(Dataset):
    def __init__(self, images, transform, image_dir=IMAGE_DIR):
        """Keep the ids, country indices and coordinates of `images` (rows of subset.parquet)."""
        self.ids = images["id"].tolist()
        self.labels = torch.tensor([COUNTRIES.index(c) for c in images["country"]])
        self.coordinates = torch.tensor(
            images[["latitude", "longitude"]].to_numpy(), dtype=torch.float32
        )
        self.transform = transform
        self.image_dir = Path(image_dir)

    def __len__(self):
        """Return the number of images."""
        return len(self.ids)

    def __getitem__(self, index):
        """Return (image tensor, country index, (latitude, longitude)) of one image."""
        with Image.open(self.image_dir / f"{self.ids[index]}.jpg") as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.labels[index], self.coordinates[index]


def make_transform(image_size, mean, std):
    """Resize the whole image to a square without cropping, then normalize it."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
