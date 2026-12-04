from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional

from geo_guesser_predictor.data.subset import COUNTRIES

IMAGE_DIR = Path("data/images")
BICUBIC = transforms.InterpolationMode.BICUBIC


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


def make_transform(image_size, mean, std, augmentation=None):
    """Squash the image to a square and normalize it, augmenting it if `augmentation` is given."""
    size = (image_size, image_size)
    if augmentation is None:
        return transforms.Compose(
            [
                transforms.Resize(size, interpolation=BICUBIC, antialias=True),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    jitter = augmentation["color_jitter"]
    return transforms.Compose(
        [
            AreaCrop(size, augmentation["crop_scale"]),
            transforms.ColorJitter(
                brightness=jitter, contrast=jitter, saturation=jitter
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=augmentation["random_erasing"]),
        ]
    )


class AreaCrop:
    def __init__(self, size, scale):
        """Crop a random part of `scale` (low, high) of the area, keeping the aspect ratio."""
        self.size = size
        self.scale = list(scale)

    def __call__(self, image):
        """Crop the image and squash the crop to `size`, like the whole image at evaluation."""
        aspect = image.width / image.height
        top, left, height, width = transforms.RandomResizedCrop.get_params(
            image, self.scale, [aspect, aspect]
        )
        return functional.resized_crop(
            image, top, left, height, width, self.size, BICUBIC, antialias=True
        )
