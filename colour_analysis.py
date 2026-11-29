"""Explain an image's RGB/HSV colour independently of the 700-feature classifier.

Scores compare whole-image colour distributions with references from the training
partition. They are independent similarities, not class probabilities or accuracy.
Background, illumination and camera settings therefore affect the measurement.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

from image_features import load_image

VERSION = "rgb_hsv_training_profiles_v1"
CATEGORIES = ("unripe", "partially_ripe", "ripe", "overripe", "empty", "damaged")
RGB_BINS = 16
HUE_BINS = 36
SV_BINS = 16
MIN_SATURATION = 0.05
MIN_VALUE = 0.05
WEIGHTS = {"rgb": 0.25, "hue": 0.30, "saturation": 0.20, "value": 0.25}

ALGORITHM = {
    "image_preparation": "EXIF transpose, RGB conversion, 224 x 224 resize using image_features.load_image",
    "region": "whole image; no bunch segmentation or background removal",
    "hue_units": "degrees [0, 360); saturation and value reported as percentages",
    "chromatic_pixel": "saturation >= 0.05 and value >= 0.05",
    "hue_mean": "saturation-weighted circular mean of chromatic pixels; undefined with no chromatic pixels or resultant concentration <= 1e-6",
    "wheel": "x = mean_saturation * sin(hue); y = mean_saturation * cos(hue); red 0 degrees at top, green 120 degrees lower right, blue 240 degrees lower left; undefined hue at centre",
    "histograms": {"rgb_bins_per_channel": RGB_BINS, "hue_bins": HUE_BINS, "saturation_bins": SV_BINS, "value_bins": SV_BINS},
    "reference": "per-class arithmetic mean of image-normalized histograms and colour vectors from deterministic train-only samples",
    "similarity_formula": "100 * (0.25 * mean RGB histogram intersection + 0.30 * hue/achromatic histogram intersection + 0.20 * saturation histogram intersection + 0.25 * value histogram intersection)",
    "histogram_intersection": "sum(min(query_bin, reference_bin)); each distribution sums to 1",
    "hue_comparison": "saturation-weighted 36-bin hue histogram is circularly smoothed with weights [0.25, 0.5, 0.25], multiplied by chromatic pixel fraction, and combined with an achromatic mass of 1 - chromatic pixel fraction",
    "score_meaning": "independent colour similarity from 0 to 100; scores need not sum to 100 and are not probability, model confidence, or accuracy",
}


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB -> HSV with unquantized circular hue in degrees."""
    values = rgb.astype(np.float64) / 255.0
    maximum = values.max(axis=-1)
    minimum = values.min(axis=-1)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    nonzero = delta > 0
    red, green, blue = (values[..., i] for i in range(3))
    # Tie handling is explicit: red first, then green, then blue.
    is_red = nonzero & (maximum == red)
    is_green = nonzero & ~is_red & (maximum == green)
    is_blue = nonzero & ~is_red & ~is_green
    hue[is_red] = ((green[is_red] - blue[is_red]) / delta[is_red]) % 6
    hue[is_green] = (blue[is_green] - red[is_green]) / delta[is_green] + 2
    hue[is_blue] = (red[is_blue] - green[is_blue]) / delta[is_blue] + 4
    hue = (hue * 60) % 360
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
    return hue, saturation, maximum


def _normalized_hist(values: np.ndarray, bins: int, interval: tuple[float, float], weights: np.ndarray | None = None) -> list[float]:
    counts = np.histogram(values, bins=bins, range=interval, weights=weights)[0].astype(np.float64)
    total = counts.sum()
    return (counts / total if total > 0 else counts).tolist()


def measure_colour(image: str | Path | BinaryIO | Image.Image) -> dict:
    """Measure a copied/prepared image; never modifies the caller's PIL image."""
    prepared = load_image(image)
    rgb = np.asarray(prepared, dtype=np.uint8)
    hue, saturation, value = _rgb_to_hsv(rgb)
    chromatic = (saturation >= MIN_SATURATION) & (value >= MIN_VALUE)
    chromatic_fraction = float(chromatic.mean())
    hue_weights = saturation[chromatic]
    weight_sum = float(hue_weights.sum())
    if weight_sum > 0:
        angle = np.deg2rad(hue[chromatic])
        mean_cos = float(np.dot(hue_weights, np.cos(angle)) / weight_sum)
        mean_sin = float(np.dot(hue_weights, np.sin(angle)) / weight_sum)
        concentration = float(np.hypot(mean_cos, mean_sin))
        hue_mean = float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360) if concentration > 1e-6 else None
        if hue_mean is not None and (hue_mean > 360 - 1e-10 or hue_mean < 1e-10):
            hue_mean = 0.0
    else:
        mean_cos = mean_sin = concentration = 0.0
        hue_mean = None
    mean_saturation, mean_value = float(saturation.mean()), float(value.mean())
    wheel_x = mean_saturation * float(np.sin(np.deg2rad(hue_mean))) if hue_mean is not None else 0.0
    wheel_y = mean_saturation * float(np.cos(np.deg2rad(hue_mean))) if hue_mean is not None else 0.0
    rgb_mean = rgb.mean(axis=(0, 1)).tolist()
    rgb_hist = {name: _normalized_hist(rgb[..., index], RGB_BINS, (0, 256)) for index, name in enumerate(("red", "green", "blue"))}
    hsv_hist = {
        "hue": _normalized_hist(hue[chromatic], HUE_BINS, (0, 360), hue_weights),
        "saturation": _normalized_hist(saturation, SV_BINS, (0, 1)),
        "value": _normalized_hist(value, SV_BINS, (0, 1)),
    }
    # The compact vector is also stored to make references auditable/reusable.
    colour_vector = [v / 255 for v in rgb_mean] + [mean_saturation * mean_cos, mean_saturation * mean_sin, mean_saturation, mean_value]
    for name in ("red", "green", "blue"):
        colour_vector.extend(rgb_hist[name])
    for name in ("hue", "saturation", "value"):
        colour_vector.extend(hsv_hist[name])
    return {
        "rgb_mean": rgb_mean,
        "hue_degrees": hue_mean,
        "hue_concentration": concentration,
        "saturation_pct": mean_saturation * 100,
        "value_pct": mean_value * 100,
        "wheel_x": wheel_x, "wheel_y": wheel_y,
        "chromatic_fraction": chromatic_fraction,
        "rgb_hist": rgb_hist, "hsv_hist": hsv_hist,
        "rgb_bin_centres": ((np.arange(RGB_BINS) + 0.5) * 256 / RGB_BINS).tolist(),
        "hue_bin_centres": ((np.arange(HUE_BINS) + 0.5) * 360 / HUE_BINS).tolist(),
        "sv_bin_centres_pct": ((np.arange(SV_BINS) + 0.5) * 100 / SV_BINS).tolist(),
        "colour_vector": colour_vector,
        "image_size": list(prepared.size),
    }


def _intersection(first: list[float] | np.ndarray, second: list[float] | np.ndarray) -> float:
    return float(np.minimum(np.asarray(first), np.asarray(second)).sum())


def _hue_distribution(measurement: dict) -> np.ndarray:
    hue = np.asarray(measurement["hsv_hist"]["hue"], dtype=float)
    smoothed = 0.5 * hue + 0.25 * np.roll(hue, 1) + 0.25 * np.roll(hue, -1)
    fraction = float(measurement["chromatic_fraction"])
    return np.concatenate((smoothed * fraction, [1 - fraction]))


def score_colour(measurement: dict, reference: dict) -> tuple[float, dict[str, float]]:
    """Bounded colour overlap; the weights are published in ALGORITHM."""
    components = {
        "rgb": float(np.mean([_intersection(measurement["rgb_hist"][name], reference["rgb_hist"][name]) for name in ("red", "green", "blue")])),
        "hue": _intersection(_hue_distribution(measurement), _hue_distribution(reference)),
        "saturation": _intersection(measurement["hsv_hist"]["saturation"], reference["hsv_hist"]["saturation"]),
        "value": _intersection(measurement["hsv_hist"]["value"], reference["hsv_hist"]["value"]),
    }
    score = float(np.clip(100 * sum(WEIGHTS[name] * value for name, value in components.items()), 0, 100))
    return score, {name: round(float(np.clip(value * 100, 0, 100)), 4) for name, value in components.items()}


def validate_profiles(profiles: dict) -> None:
    """Reject mismatched or corrupted profiles before displaying a score."""
    if profiles.get("version") != VERSION:
        raise ValueError("Colour profile version is unsupported; run build_colour_profiles.py.")
    classes = profiles.get("classes", [])
    if len(classes) != len(CATEGORIES) or {r.get("category") for r in classes} != set(CATEGORIES):
        raise ValueError("Colour profiles must contain all six bunch categories exactly once.")
    for reference in classes:
        if reference.get("image_count", 0) < 1:
            raise ValueError("Colour profile has no training references.")
        for name, bins in (("red", RGB_BINS), ("green", RGB_BINS), ("blue", RGB_BINS), ("hue", HUE_BINS), ("saturation", SV_BINS), ("value", SV_BINS)):
            histogram = reference["rgb_hist" if name in ("red", "green", "blue") else "hsv_hist"][name]
            array = np.asarray(histogram, dtype=float)
            if array.shape != (bins,) or not np.isfinite(array).all() or np.any(array < 0):
                raise ValueError("Colour profile contains an invalid histogram.")
            if name != "hue" and not np.isclose(array.sum(), 1, atol=1e-6):
                raise ValueError("Colour profile histogram is not normalized.")
            if name == "hue" and not (np.isclose(array.sum(), 1, atol=1e-6) or np.isclose(array.sum(), 0, atol=1e-6)):
                raise ValueError("Colour profile hue histogram is not normalized.")
        if not 0 <= reference.get("chromatic_fraction", -1) <= 1:
            raise ValueError("Colour profile chromatic fraction is invalid.")


def load_profiles(path: str | Path) -> dict:
    profiles = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_profiles(profiles)
    return profiles


def analyse_colour(image: str | Path | BinaryIO | Image.Image, profiles: dict) -> dict:
    """Public dashboard API: measured colour, six scores and profile metadata."""
    validate_profiles(profiles)
    result = measure_colour(image)
    result["scores"] = []
    for reference in profiles["classes"]:
        score, components = score_colour(result, reference)
        result["scores"].append({
            "category": reference["category"],
            "label": reference["category"].replace("_", " ").title(),
            "score": round(score, 4),
            "reference_images": reference["image_count"],
            "components": components,
        })
    result["scores"].sort(key=lambda item: (-item["score"], item["category"]))
    result["profile_metadata"] = {
        "version": profiles["version"],
        "built_at_utc": profiles.get("built_at_utc"),
        "total_reference_images": profiles["provenance"]["total_reference_images"],
        "partition": profiles["provenance"]["partition"],
        "split_manifest_sha256": profiles["provenance"]["split_manifest_sha256"],
        "score_meaning": ALGORITHM["score_meaning"],
        "region": ALGORITHM["region"],
    }
    return result
