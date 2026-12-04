import timm
import torch
from torch import nn

NUM_COUNTRIES = 14
TASKS = ("country", "coordinates", "both")
NEEDS_IMAGE_SIZE = ("deit3", "swin")


class GeoModel(nn.Module):
    def __init__(self, encoder_name, task, image_size, pretrained=True):
        """Build a timm encoder with a country head, a coordinate head or both."""
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")

        if encoder_name.startswith(NEEDS_IMAGE_SIZE):
            self.encoder = timm.create_model(
                encoder_name, pretrained=pretrained, num_classes=0, img_size=image_size
            )
        else:
            self.encoder = timm.create_model(
                encoder_name, pretrained=pretrained, num_classes=0
            )
        features = self.encoder.num_features

        self.country_head = None
        self.coordinate_head = None
        if task in ("country", "both"):
            self.country_head = nn.Linear(features, NUM_COUNTRIES)
        if task in ("coordinates", "both"):
            self.coordinate_head = nn.Linear(features, 2)

        self.register_buffer("coordinate_mean", torch.zeros(2))
        self.register_buffer("coordinate_std", torch.ones(2))

    def set_coordinate_scale(self, coordinates):
        """Set the mean and std used to standardize (latitude, longitude) of training images."""
        coordinates = torch.tensor(coordinates, dtype=torch.float32)
        self.coordinate_mean.copy_(coordinates.mean(dim=0))
        self.coordinate_std.copy_(coordinates.std(dim=0))

    def forward(self, images):
        """Return (country logits, coordinates in degrees). Missing head gives None."""
        features = self.encoder(images)

        logits = None
        if self.country_head is not None:
            logits = self.country_head(features)

        coordinates = None
        if self.coordinate_head is not None:
            standardized = self.coordinate_head(features)
            coordinates = standardized * self.coordinate_std + self.coordinate_mean

        return logits, coordinates
