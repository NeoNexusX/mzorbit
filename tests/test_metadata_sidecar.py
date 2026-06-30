import json
from pathlib import Path

from mzorbit.features.metadata.instrument import build_instrument_metadata
from mzorbit.features.metadata.resolution import (
    compute_missing_fields,
    resolve_dataset_metadata,
)
from mzorbit.features.metadata.data import (
    dataset_metadata_sidecar_path,
    load_dataset_metadata_sidecar,
    write_dataset_metadata_sidecar,
)
from mzorbit.features.metadata.models import DatasetMetadata
from mzorbit.features.metadata.tools import save_dataset_metadata


_BIOLOGICAL = {
    "sample": {
        "sample_id": "S1",
        "organism": "Mus musculus",
        "organism_part": "brain",
        "tissue_region": "cortex",
        "sample_type": "tissue",
        "condition": "control",
        "group_label": "g1",
    },
    "preparation": {"prep_method": "matrix spray"},
    "binding": {"imzml_file_name": "sample.imzML"},
}
_INSTRUMENT = {
    "polarity": "positive",
    "ionisation_source": "MALDI",
    "analyzer": "TOF",
    "solvent": "DHB",
    "sample_stabilization": "fresh_frozen",
    "spectrum_mode": "centroid",  # file-owned: must be rejected
}
_METADATA = {"biological": _BIOLOGICAL, "instrument": _INSTRUMENT}


def test_sidecar_roundtrip_and_readthrough(tmp_path) -> None:
    imzml_path = str(tmp_path / "sample.imzML")

    result = save_dataset_metadata(imzml_path, metadata=_METADATA)
    assert result.ok
    sidecar_path = dataset_metadata_sidecar_path(imzml_path)
    assert sidecar_path.exists()
    assert sidecar_path.name == "sample_meta.json"

    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert set(payload) == {"biological", "instrument", "schema_version"}

    # Read-through with no explicit input and no data manager.
    warnings: list[str] = []
    sidecar_data = load_dataset_metadata_sidecar(imzml_path, warnings)
    dataset = resolve_dataset_metadata(sidecar_payload=sidecar_data, imzml_path=imzml_path)
    assert dataset.source == "sidecar"
    assert dataset.biological is not None
    assert dataset.biological.organism == "Mus musculus"
    assert dataset.instrument.polarity == "positive"
    assert dataset.instrument.field_provenance["polarity"] == "user"
    # No data manager -> file-owned fields stay empty (never cached in sidecars).
    assert dataset.instrument.spectrum_mode is None


def test_inline_metadata_takes_precedence_over_sidecar(tmp_path) -> None:
    imzml_path = str(tmp_path / "sample.imzML")
    write_dataset_metadata_sidecar(
        imzml_path,
        biological=None,
        instrument_user_fields={"polarity": "negative"},
    )

    warnings: list[str] = []
    sidecar_payload = load_dataset_metadata_sidecar(imzml_path, warnings)
    dataset = resolve_dataset_metadata(metadata=_METADATA, sidecar_payload=sidecar_payload, imzml_path=imzml_path)
    assert dataset.source == "inline"
    assert dataset.instrument.polarity == "positive"


def test_save_dataset_metadata_writes_single_sidecar_and_rejects_file_fields(tmp_path) -> None:
    imzml_path = str(tmp_path / "sample.imzML")

    result = save_dataset_metadata(imzml_path, metadata=_METADATA)

    assert result.ok
    assert any("spectrum_mode" in warning for warning in result.warnings)
    assert dataset_metadata_sidecar_path(imzml_path).exists()
    # No more split _bio_meta.json / _instr_meta.json files.
    assert not Path(str(tmp_path / "sample_bio_meta.json")).exists()
    assert not Path(str(tmp_path / "sample_instr_meta.json")).exists()

    payload = json.loads(dataset_metadata_sidecar_path(imzml_path).read_text(encoding="utf-8"))
    assert "spectrum_mode" not in payload["instrument"]  # file-owned field never persisted
    assert payload["instrument"]["polarity"] == "positive"


def test_compute_missing_fields_flags_required_then_clears() -> None:
    empty = DatasetMetadata(biological=None, instrument=None)
    missing = compute_missing_fields(empty)
    required_paths = {item["path"] for item in missing if item["required"]}
    assert {
        "biological.sample.sample_id",
        "biological.sample.organism",
        "biological.sample.organism_part",
    } <= required_paths

    dataset = resolve_dataset_metadata(metadata=_METADATA)
    instrument = build_instrument_metadata(
        file_fields={},
        user_fields={
            "polarity": "positive",
            "ionisation_source": "MALDI",
            "analyzer": "TOF",
            "solvent": "DHB",
            "sample_stabilization": "fresh_frozen",
        },
    )
    full = DatasetMetadata(biological=dataset.biological, instrument=instrument)
    assert not any(item["required"] for item in compute_missing_fields(full))
