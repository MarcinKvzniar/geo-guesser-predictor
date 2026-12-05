import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def make_scheduler(optimizer, epochs, warmup_epochs, steps_per_epoch):
    """Raise the learning rate linearly during warmup, then lower it along a cosine to zero."""
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def compute_loss(
    model, logits, coordinates, labels, true_coordinates, coordinate_loss_weight
):
    """Return L_cls, L_reg or L_cls + lambda * L_reg, depending on the heads the model has."""
    if coordinates is not None:
        error = (coordinates - true_coordinates) / model.coordinate_std
        regression_loss = (error**2).mean()
    if logits is None:
        return regression_loss
    classification_loss = F.cross_entropy(logits, labels)
    if coordinates is None:
        return classification_loss
    return classification_loss + coordinate_loss_weight * regression_loss


def train_one_epoch(
    model, loader, optimizer, scheduler, device, coordinate_loss_weight
):
    """Train for one epoch and return the mean loss and, with a country head, the accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    for images, labels, true_coordinates in tqdm(loader, desc="train", leave=False):
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        true_coordinates = true_coordinates.to(device)

        with autocast(device):
            logits, coordinates = model(images)
            loss = compute_loss(
                model,
                logits,
                coordinates,
                labels,
                true_coordinates,
                coordinate_loss_weight,
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * len(labels)
        if logits is not None:
            correct += (logits.argmax(dim=1) == labels).sum().item()

    result = {"train_loss": round(total_loss / len(loader.dataset), 4)}
    if model.country_head is not None:
        result["train_accuracy"] = round(correct / len(loader.dataset), 4)
    return result


@torch.no_grad()
def predict(model, loader, device, coordinate_loss_weight):
    """Return country probabilities and coordinates of every image (None for a missing head) and the mean loss."""
    model.eval()
    probabilities = []
    coordinates = []
    total_loss = 0.0
    for images, labels, true_coordinates in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        true_coordinates = true_coordinates.to(device)
        with autocast(device):
            batch_logits, batch_coordinates = model(images)
            loss = compute_loss(
                model,
                batch_logits,
                batch_coordinates,
                labels,
                true_coordinates,
                coordinate_loss_weight,
            )
        total_loss += loss.item() * len(labels)
        if batch_logits is not None:
            probabilities.append(batch_logits.float().softmax(dim=1).cpu().numpy())
        if batch_coordinates is not None:
            coordinates.append(batch_coordinates.float().cpu().numpy())

    probabilities = np.concatenate(probabilities) if probabilities else None
    coordinates = np.concatenate(coordinates) if coordinates else None
    loss = round(total_loss / len(loader.dataset), 4)
    return probabilities, coordinates, loss


def autocast(device):
    """Run in bfloat16 on a GPU to save memory, and in float32 on a CPU."""
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )
