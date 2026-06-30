from __future__ import annotations

from typing import Any

import numpy as np


def normalize_mask_image(mask_image: np.ndarray) -> np.ndarray:
    array = np.asarray(mask_image)
    if array.ndim == 2:
        grayscale = array.astype(np.float32)
    elif array.ndim == 3 and array.shape[2] >= 3:
        grayscale = np.mean(array[..., :3].astype(np.float32), axis=2)
    else:
        raise ValueError("Mask PNG must be a grayscale or RGB/RGBA image.")

    if grayscale.size == 0:
        raise ValueError("Mask PNG is empty.")

    max_value = float(np.max(grayscale))
    if max_value > 1.0:
        grayscale = grayscale / 255.0
    return grayscale


def binarize_mask_image(
    mask_image: np.ndarray,
    *,
    threshold: float,
    keep_mode: str,
) -> np.ndarray:
    normalized_mode = keep_mode.strip().lower()
    if normalized_mode not in {"white_foreground", "black_foreground"}:
        raise ValueError("keep_mode must be 'white_foreground' or 'black_foreground'.")

    if normalized_mode == "white_foreground":
        return mask_image >= float(threshold)
    return mask_image <= float(threshold)


def select_coordinates_from_mask(
    coordinate_rows: list[tuple[int, int, float]],
    binary_mask: np.ndarray,
    image_meta: dict[str, Any],
) -> list[list[int]]:
    min_x = int(image_meta["min_x"])
    min_y = int(image_meta["min_y"])
    selected: list[list[int]] = []
    for x_value, y_value, _ in coordinate_rows:
        row_index = int(y_value) - min_y
        col_index = int(x_value) - min_x
        if bool(binary_mask[row_index, col_index]):
            selected.append([int(x_value), int(y_value), 1])
    return selected


def summarize_selected_coordinates(selected_coordinates: list[list[int]]) -> dict[str, Any]:
    if not selected_coordinates:
        return {
            "selected_count": 0,
            "min_x": None,
            "max_x": None,
            "min_y": None,
            "max_y": None,
        }

    xs = np.asarray([row[0] for row in selected_coordinates], dtype=np.int32)
    ys = np.asarray([row[1] for row in selected_coordinates], dtype=np.int32)
    return {
        "selected_count": int(len(selected_coordinates)),
        "min_x": int(np.min(xs)),
        "max_x": int(np.max(xs)),
        "min_y": int(np.min(ys)),
        "max_y": int(np.max(ys)),
    }


def validate_mask_shape(binary_mask: np.ndarray, image_meta: dict[str, Any]) -> None:
    expected_shape = (int(image_meta["height"]), int(image_meta["width"]))
    if tuple(binary_mask.shape) != expected_shape:
        raise ValueError(
            "Mask PNG dimensions do not match the dataset raster size: "
            f"{tuple(binary_mask.shape)} != {expected_shape}."
        )
