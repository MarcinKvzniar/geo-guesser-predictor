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