"""Train one experiment with the dev or cv protocol.

    uv run python scripts/train.py configs/experiment/effnetv2s_336_a1_country.yaml --protocol dev

dev    train on tune_train, evaluate on tune_val after every epoch
cv     the 10 runs of 5x2 cross-validation, finished runs are skipped
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import timm
import torch
import yaml
from timm.data import resolve_model_data_config
from torch.utils.data import DataLoader

from geo_guesser_predictor.config import load_config, read_yaml
from geo_guesser_predictor.data.dataset import GeoDataset, make_transform
from geo_guesser_predictor.data.folds import FOLDS_PATH, cv_runs
from geo_guesser_predictor.data.subset import SUBSET_PATH
from geo_guesser_predictor.evaluation.metrics import compute_metrics, make_predictions
from geo_guesser_predictor.models.model import GeoModel
from geo_guesser_predictor.training.trainer import (
    make_scheduler,
    predict,
    train_one_epoch,
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--protocol", choices=("dev", "cv"), required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="2 epochs on 64 images into outputs/smoke/"
    )
    parser.add_argument(
        "--grad-checkpointing", action="store_true", help="less GPU memory, slower"
    )
    parser.add_argument("--save-weights", action="store_true", help="save model.pt")
    parser.add_argument("--workers", type=int, default=8, help="image loaders")
    args = parser.parse_args()

    config = load_config(args.experiment)
    output_dir = Path("outputs") / args.experiment.stem / args.protocol
    if args.smoke:
        config["epochs"] = 2
        output_dir = Path("outputs/smoke") / args.experiment.stem / args.protocol

    subset = pd.read_parquet(SUBSET_PATH)
    if args.protocol == "dev":
        train = subset[subset["split"] == "tune_train"]
        evaluation = subset[subset["split"] == "tune_val"]
        run(config, train, evaluation, output_dir, args)
    else:
        folds = pd.read_parquet(FOLDS_PATH)
        for repeat, fold, train, evaluation in cv_runs(subset, folds):
            run(config, train, evaluation, output_dir / f"r{repeat}f{fold}", args)


def run(config, train, evaluation, run_dir, args):
    """Train one model and save its config, predictions and metrics to `run_dir`."""
    if (run_dir / "metrics.json").exists():
        if read_yaml(run_dir / "config.yaml") != config:
            raise SystemExit(f"{run_dir} was trained with another config")
        print(f"{run_dir} is done, skipping")
        return
    if args.smoke:
        train = train.sample(64, random_state=0)
        evaluation = evaluation.sample(64, random_state=0)

    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = make_model(config, train, device, args.grad_checkpointing)
    train_loader, eval_loader = make_loaders(
        config, model, train, evaluation, args.workers
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["model"]["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = make_scheduler(
        optimizer, config["epochs"], config["warmup_epochs"], len(train_loader)
    )

    history = []
    for epoch in range(1, config["epochs"] + 1):
        row = {"epoch": epoch}
        start = time.perf_counter()
        row.update(
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                config["coordinate_loss_weight"],
            )
        )
        row["train_images_per_second"] = round(
            len(train) / (time.perf_counter() - start), 1
        )

        if args.protocol == "dev" or epoch == config["epochs"]:
            start = time.perf_counter()
            probabilities, coordinates, val_loss = predict(
                model, eval_loader, device, config["coordinate_loss_weight"]
            )
            row["eval_images_per_second"] = round(
                len(evaluation) / (time.perf_counter() - start), 1
            )
            row["val_loss"] = val_loss
            predictions = make_predictions(
                evaluation, train, probabilities, coordinates
            )
            row.update(compute_metrics(predictions))
        history.append(row)
        print(row, flush=True)

    metrics = dict(history[-1])
    metrics["train_images"] = len(train)
    metrics["eval_images"] = len(evaluation)
    metrics["grad_checkpointing"] = args.grad_checkpointing
    metrics["git_commit"] = git_commit()
    metrics["torch"] = torch.__version__
    metrics["timm"] = timm.__version__
    metrics["gpu"] = None
    metrics["peak_gpu_memory_gb"] = None
    if device.type == "cuda":
        metrics["gpu"] = torch.cuda.get_device_name()
        metrics["peak_gpu_memory_gb"] = round(
            torch.cuda.max_memory_allocated() / 2**30, 2
        )
    metrics["history"] = history

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if args.save_weights:
        checkpoint = {"config": config, "state_dict": model.state_dict()}
        torch.save(checkpoint, run_dir / "model.pt")
    print(f"saved {run_dir}", flush=True)


def make_model(config, train, device, grad_checkpointing):
    """Build the model with the coordinate scale of the training images on `device`."""
    model = GeoModel(config["model"]["encoder"], config["task"], config["image_size"])
    model.set_coordinate_scale(train[["latitude", "longitude"]].to_numpy())
    model.encoder.set_grad_checkpointing(grad_checkpointing)
    return model.to(device, memory_format=torch.channels_last)


def make_loaders(config, model, train, evaluation, workers):
    """Return the shuffled, augmented train loader and the evaluation loader."""
    data_config = resolve_model_data_config(model.encoder)
    mean, std = data_config["mean"], data_config["std"]
    size = config["image_size"]
    train_set = GeoDataset(
        train, make_transform(size, mean, std, config["augmentation"])
    )
    eval_set = GeoDataset(evaluation, make_transform(size, mean, std))
    train_loader = DataLoader(
        train_set, config["batch_size"], shuffle=True, num_workers=workers
    )
    eval_loader = DataLoader(eval_set, config["batch_size"], num_workers=workers)
    return train_loader, eval_loader


def git_commit():
    """Return the current commit hash, with "-dirty" if tracked files have uncommitted changes."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    changes = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if changes:
        commit += "-dirty"
    return commit


if __name__ == "__main__":
    main()
