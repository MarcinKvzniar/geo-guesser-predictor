# Visual Geolocation

Predicting the region and GPS coordinates of street-level images, using a European subset of
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m)
([paper](https://osv5m.github.io/cvpr-static.pdf)).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu    # CPU only
uv sync --extra gpu    # CUDA 13.0
```

## Data

The images are not included in this repository. 
To download them into `data/images/` (about 8 GB), run this from the repository root:

```bash
uv run python -m geo_guesser_predictor.data.download
```

Run it again to resume an interrupted download. The list of images and their splits is in
`configs/subset.parquet`.

### Split

The subset covers 14 European countries: DE, FR, GB, SE, IT, PL, ES, RO, PT, FI, GR, IE, NO and BY.
It has three parts:

| Part | Used for | Images per country |
|---|---|---|
| `cv` | 5x2 cross-validation, which gives all reported results | 10,000 (Romania 7,107) |
| `tune_train` | training in the development protocol (tuning) | 1,000 |
| `tune_val` | evaluation in the development protocol (tuning) | 1,000 |

The tuning parts never enter cross-validation. There is no separate test set. The official split
is not used. Instead:

- no contributor has images in two parts, so a model can't recognize possible contributor artifacts,
- no image is closer than 1 km to an image of another part,
- no contributor has more than 2,000 `cv` images or 200 tuning images in one country.

`configs/subset.parquet` is committed. To rebuild it from the dataset's metadata (about 3 GB,
downloaded into `data/raw/`), run:

```bash
uv run python -m geo_guesser_predictor.data.subset
```

The 5x2 cross-validation folds are in `configs/folds.parquet`: in each of 5 repeats, the `cv`
pool is split into two halves that keep contributors whole and countries balanced. Each run drops
the training images within 1 km of its evaluation half. To rebuild the folds:

```bash
uv run python -m geo_guesser_predictor.data.folds
```

## Configs

```
configs/
  train.yaml        shared training recipe and default choices
  model/            one file per encoder: timm checkpoint and learning rate
  augmentation/     augmentation sets a0 (none), a1 (light) and a2 (strong)
  experiment/       one file per experiment
```

An experiment file picks a model and an augmentation set and overrides keys of `train.yaml`:

```yaml
# configs/experiment/deit3s_336_a1_country.yaml
defaults:
  model: deit3s
  augmentation: a1
task: country                # country, coordinates or both
image_size: 336
```

Name experiment files `<model>_<size>_<augmentation>_<task>.yaml`, adding `_l<lambda>` for a
`coordinate_loss_weight` other than 1. A misspelled key raises an error.

## Running experiments

```bash
uv run python scripts/train.py configs/experiment/<name>.yaml --protocol dev   # tuning
uv run python scripts/train.py configs/experiment/<name>.yaml --protocol cv    # 10 runs
uv run python scripts/results.py                                               # tables
```

- `dev` trains on `tune_train` and evaluates on `tune_val` after every epoch.
- `cv` runs the 10 runs of 5x2 cross-validation. Finished runs are skipped, so run it again to
  resume. A run folder trained with a different config stops the script.
- `--smoke` trains 2 epochs on 64 images into `outputs/smoke/`, to check a config quickly.
- `--grad-checkpointing` saves GPU memory at about 20-30% more training time, with the same
  results. Use it when a model does not fit, instead of a smaller batch.
- `--workers` sets the number of image loading processes (default 8).
- `--save-weights` also saves the trained model with its config to `model.pt` (about 100 MB per
  run), for `scripts/predict.py`.

Each run writes to `outputs/<experiment>/<protocol>/` (for `cv`, one folder per run, `r0f0` to
`r4f1`):

- `config.yaml`: the full config of the run,
- `predictions.parquet`: one row per evaluated image, with the true and predicted country and
  coordinates and the 14 country probabilities,
- `metrics.json`: Accuracy, Macro-F1, median and mean error (km), Acc@100/500 km and GeoScore,
  throughput (images per second), GPU, peak GPU memory and the history of every epoch.

A model without a coordinate head predicts the spherical centroid of the predicted country, and a
model without a country head predicts the country of the nearest training image. Both use only the
run's training images.