# Visual Geolocation

Predicting the region and GPS coordinates of street-level images, using a European subset of
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m)
([paper](https://osv5m.github.io/cvpr-static.pdf)).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Data

The images are not included in this repository. 
To download them into `data/images/` (about 8 GB), run this from the repository root:

```bash
uv run python -m geo_guesser_predictor.data.download
```

Run it again to resume an interrupted download. The list of images and their splits is in
`configs/subset.parquet`.

### Train, val and test split

The subset covers 14 European countries: DE, FR, GB, SE, IT, PL, ES, RO, PT, FI, GR, IE, NO and BY.
Per country it has 10,000 train images and 1,000 val and 1,000 test images (Romania has fewer train
images). The official split is not used. Instead:

- no contributor has images in two splits, so a model can't recognize a split by its camera or car,
- no image is closer than 1 km to an image of another split,
- no contributor has more than 2,000 train or 200 val or test images in one country.

`configs/subset.parquet` is committed. To rebuild it from the dataset's metadata (about 3 GB,
downloaded into `data/raw/`), run:

```bash
uv run python -m geo_guesser_predictor.data.subset
```