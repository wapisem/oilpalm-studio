from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (224, 224)
CNN_MAP_SIZE = (64, 64)
CNN_POOL_GRID = (4, 4)


def cnn_filter_bank() -> dict[str, np.ndarray]:
    return {
        "edge_horizontal": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
        "edge_vertical": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
        "edge_diagonal_a": np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32),
        "edge_diagonal_b": np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32),
        "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32),
        "center_surround": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
        "soft_blur": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0,
        "spot_detector": np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32),
    }


def get_image_feature_names() -> list[str]:
    names = [
        "rgb_red_mean",
        "rgb_green_mean",
        "rgb_blue_mean",
        "rgb_red_std",
        "rgb_green_std",
        "rgb_blue_std",
        "hue_mean",
        "saturation_mean",
        "value_mean",
        "hue_std",
        "saturation_std",
        "value_std",
        "red_green_ratio",
        "red_blue_ratio",
        "green_blue_ratio",
        "red_pixel_ratio",
        "orange_yellow_pixel_ratio",
        "green_pixel_ratio",
        "dark_pixel_ratio",
        "bright_pixel_ratio",
        "edge_mean",
        "edge_std",
        "edge_high_ratio",
        "gray_mean",
        "gray_std",
        "gray_p10",
        "gray_p50",
        "gray_p90",
    ]

    for channel in ("red", "green", "blue"):
        for bin_index in range(8):
            names.append(f"{channel}_hist_bin_{bin_index}")

    for channel in ("gray", "hue", "saturation"):
        for row in range(8):
            for col in range(8):
                names.append(f"{channel}_thumb_{row}_{col}")

    for feature_map in ("gray", "saturation", "red_green"):
        for filter_name in cnn_filter_bank():
            for row in range(CNN_POOL_GRID[0]):
                for col in range(CNN_POOL_GRID[1]):
                    names.append(f"cnn_{feature_map}_{filter_name}_pool_{row}_{col}")
            names.append(f"cnn_{feature_map}_{filter_name}_mean")
            names.append(f"cnn_{feature_map}_{filter_name}_std")
            names.append(f"cnn_{feature_map}_{filter_name}_max")

    return names


def load_image(image_source: str | Path | BinaryIO | Image.Image) -> Image.Image:
    if isinstance(image_source, Image.Image):
        image = image_source
    else:
        image = Image.open(image_source)

    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        image = image.copy()

    return image.convert("RGB").resize(IMAGE_SIZE)


def convolve2d_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 1, mode="reflect")
    output = np.zeros_like(image, dtype=np.float32)
    for row in range(kernel.shape[0]):
        for col in range(kernel.shape[1]):
            output += kernel[row, col] * padded[row : row + image.shape[0], col : col + image.shape[1]]
    return output


def pooled_activation_features(feature_map: np.ndarray, prefix: str) -> list[float]:
    features = []
    rows, cols = CNN_POOL_GRID
    row_step = feature_map.shape[0] // rows
    col_step = feature_map.shape[1] // cols

    for row in range(rows):
        for col in range(cols):
            patch = feature_map[
                row * row_step : (row + 1) * row_step,
                col * col_step : (col + 1) * col_step,
            ]
            features.append(float(patch.mean()))

    features.extend(
        [
            float(feature_map.mean()),
            float(feature_map.std()),
            float(feature_map.max()),
        ]
    )
    return features


def extract_cnn_style_features(red: np.ndarray, green: np.ndarray, gray: np.ndarray, saturation: np.ndarray) -> list[float]:
    gray_small = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize(CNN_MAP_SIZE)).astype(np.float32) / 255.0
    saturation_small = np.asarray(Image.fromarray((saturation * 255).astype(np.uint8)).resize(CNN_MAP_SIZE)).astype(np.float32) / 255.0
    red_green = np.clip((red - green + 1.0) / 2.0, 0.0, 1.0)
    red_green_small = np.asarray(Image.fromarray((red_green * 255).astype(np.uint8)).resize(CNN_MAP_SIZE)).astype(np.float32) / 255.0

    features = []
    maps = {
        "gray": gray_small,
        "saturation": saturation_small,
        "red_green": red_green_small,
    }
    for map_name, feature_map in maps.items():
        for filter_name, kernel in cnn_filter_bank().items():
            activation = np.maximum(convolve2d_same(feature_map, kernel), 0.0)
            features.extend(pooled_activation_features(activation, f"{map_name}_{filter_name}"))
    return features


def extract_image_features(image_source: str | Path | BinaryIO | Image.Image) -> np.ndarray:
    image = load_image(image_source)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    hsv = np.asarray(image.convert("HSV")).astype(np.float32)
    hsv[..., 0] = hsv[..., 0] / 255.0 * 360.0
    hsv[..., 1:] = hsv[..., 1:] / 255.0

    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]

    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    grad_y, grad_x = np.gradient(gray)
    edge = np.sqrt((grad_x * grad_x) + (grad_y * grad_y))

    eps = 1e-6
    features = [
        float(red.mean()),
        float(green.mean()),
        float(blue.mean()),
        float(red.std()),
        float(green.std()),
        float(blue.std()),
        float(hue.mean()),
        float(saturation.mean()),
        float(value.mean()),
        float(hue.std()),
        float(saturation.std()),
        float(value.std()),
        float(red.mean() / (green.mean() + eps)),
        float(red.mean() / (blue.mean() + eps)),
        float(green.mean() / (blue.mean() + eps)),
        float(((red > 0.52) & (red > green * 1.08) & (red > blue * 1.18)).mean()),
        float(((hue >= 18) & (hue <= 65) & (saturation > 0.28)).mean()),
        float(((hue >= 70) & (hue <= 165) & (saturation > 0.22)).mean()),
        float((gray < 0.22).mean()),
        float((gray > 0.72).mean()),
        float(edge.mean()),
        float(edge.std()),
        float((edge > np.quantile(edge, 0.90)).mean()),
        float(gray.mean()),
        float(gray.std()),
        float(np.quantile(gray, 0.10)),
        float(np.quantile(gray, 0.50)),
        float(np.quantile(gray, 0.90)),
    ]

    for channel in (red, green, blue):
        hist, _ = np.histogram(channel, bins=8, range=(0.0, 1.0), density=True)
        features.extend(float(value) for value in hist)

    thumb_gray = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((8, 8))).astype(np.float32) / 255.0
    thumb_hue = np.asarray(Image.fromarray((hue / 360.0 * 255).astype(np.uint8)).resize((8, 8))).astype(np.float32) / 255.0
    thumb_saturation = np.asarray(Image.fromarray((saturation * 255).astype(np.uint8)).resize((8, 8))).astype(np.float32) / 255.0
    features.extend(float(value) for value in thumb_gray.flatten())
    features.extend(float(value) for value in thumb_hue.flatten())
    features.extend(float(value) for value in thumb_saturation.flatten())
    features.extend(extract_cnn_style_features(red, green, gray, saturation))

    return np.asarray(features, dtype=np.float32)


def extract_image_feature_frame(image_source: str | Path | BinaryIO | Image.Image):
    import pandas as pd

    return pd.DataFrame([extract_image_features(image_source)], columns=get_image_feature_names())
