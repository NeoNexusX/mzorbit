from __future__ import annotations

from pathlib import Path
from typing import Any

from massflow.preprocess.preprocessor import Preprocessor

from mzorbit.data.artifacts import copy_artifact


def run_massflow_preprocessor(
    data_manager: Any,
    *,
    operations: list[dict[str, Any]],
    batch_size: int,
    temp_dir: str,
    keep_order: bool,
) -> Any:
    preprocessor = Preprocessor(
        data_manager,
        batch_size=batch_size,
        temp_dir=temp_dir,
        keep_order=keep_order,
    )
    apply_operations(preprocessor, operations)
    return preprocessor.start()


def apply_operations(preprocessor: Preprocessor, operations: list[dict[str, Any]]) -> None:
    for operation in operations:
        name = operation["name"]
        params = operation["params"]
        method = getattr(preprocessor, name, None)
        if method is None:
            raise AttributeError(f"Preprocessor does not expose operation {name}")
        method(**params)


def persist_processed_dataset(
    processed_data_manager: Any,
    *,
    imzml_path: str,
    destination_dir: Path,
) -> dict[str, str]:
    dataset_name = Path(imzml_path).stem
    imzml_copy = copy_artifact(
        processed_data_manager.imzml_filepath,
        destination_dir / f"{dataset_name}_processed.imzML",
    )
    ibd_copy = copy_artifact(
        processed_data_manager.ibd_filepath,
        destination_dir / f"{dataset_name}_processed.ibd",
    )

    artifacts: dict[str, str] = {}
    if imzml_copy:
        artifacts["processed_imzml"] = imzml_copy
    if ibd_copy:
        artifacts["processed_ibd"] = ibd_copy
    return artifacts
