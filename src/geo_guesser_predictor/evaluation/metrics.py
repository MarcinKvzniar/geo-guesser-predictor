import numpy as np
from sklearn.neighbors import BallTree

from geo_guesser_predictor.data.subset import COUNTRIES

EARTH_RADIUS_KM = 6371.0
GEOSCORE_SCALE_KM = 1492.7


def make_predictions(evaluation, train, probabilities, coordinates):
    """Return one row per evaluated image with its true and predicted country and coordinates."""
    predictions = evaluation[["id", "country", "latitude", "longitude"]].reset_index(
        drop=True
    )

    if probabilities is not None:
        predicted_country = np.array(COUNTRIES)[probabilities.argmax(axis=1)]
    else:
        predicted_country = nearest_countries(train, coordinates)

    if coordinates is not None:
        latitude = np.clip(coordinates[:, 0], -90, 90)
        longitude = (coordinates[:, 1] + 180) % 360 - 180
    else:
        centroids = country_centroids(train)
        latitude = np.array([centroids[country][0] for country in predicted_country])
        longitude = np.array([centroids[country][1] for country in predicted_country])

    predictions["pred_country"] = predicted_country
    predictions["pred_latitude"] = latitude
    predictions["pred_longitude"] = longitude
    if probabilities is not None:
        for i, country in enumerate(COUNTRIES):
            predictions[f"p_{country}"] = probabilities[:, i]
    return predictions


def compute_metrics(predictions):
    """Return the classification and distance metrics of a predictions table, rounded to 4 decimals."""
    true_country = predictions["country"].to_numpy()
    predicted_country = predictions["pred_country"].to_numpy()
    distances = haversine_km(
        predictions["latitude"].to_numpy(),
        predictions["longitude"].to_numpy(),
        predictions["pred_latitude"].to_numpy(),
        predictions["pred_longitude"].to_numpy(),
    )
    metrics = {
        "accuracy": float(np.mean(true_country == predicted_country)),
        "macro_f1": macro_f1(true_country, predicted_country),
        "median_km": float(np.median(distances)),
        "mean_km": float(np.mean(distances)),
        "acc_100km": float(np.mean(distances <= 100)),
        "acc_500km": float(np.mean(distances <= 500)),
        "geoscore": float(np.mean(5000 * np.exp(-distances / GEOSCORE_SCALE_KM))),
    }
    return {name: round(value, 4) for name, value in metrics.items()}


def macro_f1(true_country, predicted_country):
    """Return the unweighted mean of F1 over the countries in the true or predicted labels."""
    scores = []
    for country in np.union1d(true_country, predicted_country):
        true_positive = np.sum(
            (predicted_country == country) & (true_country == country)
        )
        false_positive = np.sum(
            (predicted_country == country) & (true_country != country)
        )
        false_negative = np.sum(
            (predicted_country != country) & (true_country == country)
        )
        f1 = 2 * true_positive / (2 * true_positive + false_positive + false_negative)
        scores.append(f1)
    return float(np.mean(scores))


def haversine_km(lat1, lon1, lat2, lon2):
    """Return the great-circle distance in km between points given in degrees."""
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    a = np.sin((lat2 - lat1) / 2) ** 2
    a = a + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def country_centroids(train):
    """Return {country: (latitude, longitude)}, the spherical mean of its training images."""
    centroids = {}
    for country, images in train.groupby("country"):
        lat = np.radians(images["latitude"].to_numpy())
        lon = np.radians(images["longitude"].to_numpy())
        x = np.mean(np.cos(lat) * np.cos(lon))
        y = np.mean(np.cos(lat) * np.sin(lon))
        z = np.mean(np.sin(lat))
        centroids[country] = (
            np.degrees(np.arctan2(z, np.hypot(x, y))),
            np.degrees(np.arctan2(y, x)),
        )
    return centroids


def nearest_countries(train, coordinates):
    """Return the country of the training image nearest to each predicted (lat, lon)."""
    tree = BallTree(
        np.radians(train[["latitude", "longitude"]].to_numpy()), metric="haversine"
    )
    _, nearest = tree.query(np.radians(coordinates), k=1)
    return train["country"].to_numpy()[nearest[:, 0]]
