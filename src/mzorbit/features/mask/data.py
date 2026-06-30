from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

from mzorbit.features.mask.core import normalize_mask_image


def load_mask_png(mask_png_path: str) -> np.ndarray:
    image = plt.imread(mask_png_path)
    return normalize_mask_image(image)


def write_mask_artifacts(
    output_root: Path,
    *,
    binary_mask: np.ndarray,
    selected_coordinates: list[list[int]],
    selection_summary: dict[str, object],
) -> dict[str, str]:
    binary_png_path = output_root / "mask_binary.png"
    npy_path = output_root / "mask_binary.npy"
    coordinates_json_path = output_root / "selected_coordinates.json"
    bbox_json_path = output_root / "selected_bbox.json"

    plt.imsave(binary_png_path, binary_mask.astype(np.float32), cmap="gray")
    np.save(npy_path, binary_mask.astype(np.uint8))
    coordinates_json_path.write_text(
        json.dumps({"selected_coordinates": selected_coordinates}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    bbox_json_path.write_text(
        json.dumps(selection_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "mask_binary_png": str(binary_png_path),
        "mask_binary_npy": str(npy_path),
        "selected_coordinates_json": str(coordinates_json_path),
        "selected_bbox_json": str(bbox_json_path),
    }
