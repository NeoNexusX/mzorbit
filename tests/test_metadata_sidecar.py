import json
from pathlib import Path

from mzorbit.core.biology import (
    build_biological_metadata_from_mapping,
    build_instrument_metadata,
    compute_missing_fields,
)
from mzorbit.data.metadata import (
    bio_sidecar_path,
    instrument_sidecar_path,
    resolve_dataset_metadata,
    write_dataset_sidecars,
)
from mzorbit.models.metadata import DatasetMetadata
from mzorbit.tools.metadata import save_dataset_metadata


_GROUPED = {
    "sample": {
        "sample_id": "S1",
        "organism": "Mus musculus",
        "organism_part": "brain",
        "tissue_region": "cortex",
        "sample_type": "tissue",
        "condition": "control",
        "group_label": "g1",
    },
    "experiment": {
        "polarity": "positive",
        "ionisation_source": "MALDI",
        "analyzer": "TOF",
        "spectrum_mode": "centroid",  # file-owned: must be rejected
    },
    "preparation": {
        "prep_method": "matrix spray",
        "solvent": "DHB",
        "sample_stabilization": "fresh_frozen",
    },
    "binding": {"imzml_file_name": "sample.imzML"},
}


def test_sidecar_roundtrip_and_readthrough(tmp_path) -> None:
    imzml_path = str(tmp_path / "sample.imzML")
    biological = build_biological_metadata_from_mapping(_GROUPED, imzml_path=imzml_path)

    written = write_dataset_sidecars(
        imzml_path,
        biological=biological,
        instrument_user_fields={"polarity": "positive", "ionisation_source": "MALDI"},
    )
    assert Path(written["biological"]).exists()
    assert Path(written["instrument"]).exists()

    # Read-through with no explicit input and no data manager.
    dataset = resolve_dataset_metadata(imzml_path=imzml_path, use_sidecar=True)
    assert dataset.biological is not None
    assert dataset.biological.organism == "Mus musculus"
    assert dataset.instrument.polarity == "positive"
    assert dataset.instrument.field_provenance["polarity"] == "user"
    # No data manager → file-owned fields stay empty (never cached in sidecars).
    assert dataset.instrument.spectrum_mode is None


def test_save_dataset_metadata_writes_sidecars_and_rejects_file_fields(tmp_path) -> None:
    imzml_path = str(tmp_path / "sample.imzML")

    result = save_dataset_metadata(imzml_path, metadata=_GROUPED)

    assert result.ok
    assert any("spectrum_mode" in warning for warning in result.warnings)
    assert bio_sidecar_path(imzml_path).exists()
    assert instrument_sidecar_path(imzml_path).exists()

    instr = json.loads(instrument_sidecar_path(imzml_path).read_text(encoding="utf-8"))
    assert "spectrum_mode" not in instr  # file-owned field never persisted
    assert instr["polarity"] == "positive"


def test_compute_missing_fields_flags_required_then_clears(tmp_path) -> None:
    empty = DatasetMetadata(biological=None, instrument=None)
    missing = compute_missing_fields(empty)
    required_paths = {item["path"] for item in missing if item["required"]}
    assert {"sample.sample_id", "sample.organism", "sample.organism_part"} <= required_paths

    biological = build_biological_metadata_from_mapping(_GROUPED)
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
    full = DatasetMetadata(biological=biological, instrument=instrument)
    assert not any(item["required"] for item in compute_missing_fields(full))
