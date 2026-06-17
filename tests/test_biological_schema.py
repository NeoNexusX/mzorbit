from types import SimpleNamespace

from mzorbit.core.biology.resolution import (
    build_biological_metadata_from_mapping,
    build_biological_metadata_template,
    build_instrument_metadata,
    normalize_instrument_user_payload,
)
from mzorbit.data.imzml import extract_instrument_from_imzml
from mzorbit.models.metadata import BiologicalMetadata, BiologicalMetadataValidationError


_GROUPED_PAYLOAD = {
    "sample": {
        "sample_id": "Sample-001",
        "organism": "Mus musculus",
        "organism_part": "brain",
        "tissue_region": "cortex",
        "sample_type": "fresh frozen",
        "condition": "control",
        "group_label": "group-a",
    },
    "experiment": {
        "polarity": "POS",
        "ionisation_source": "MALDI",
        "analyzer": "TOF",
    },
    "preparation": {
        "prepMethod": "MALDI matrix spray",
        "sample_stabilization": "fresh_frozen",
    },
    "acquisition": {
        "pixel_size_x_um": 50,
        "pixel_size_y_um": "75",
    },
    "binding": {"imzml_file_name": "mouse_brain.imzML"},
    "operator": "alice",
}


def test_biological_metadata_keeps_only_human_fields() -> None:
    metadata = build_biological_metadata_from_mapping(
        _GROUPED_PAYLOAD, imzml_path="C:/data/mouse_brain.imzML"
    )

    assert metadata.sample_id == "Sample-001"
    assert metadata.sample_type == "fresh_frozen"
    assert metadata.organism == "Mus musculus"
    assert metadata.organism_part == "brain"
    assert metadata.prep_method == "MALDI matrix spray"
    assert metadata.binding is not None
    assert metadata.binding.imzml_file_name == "mouse_brain.imzML"
    assert metadata.additional_fields == {"operator": "alice"}
    # Instrument fields no longer live on biological metadata.
    assert not hasattr(metadata, "polarity")
    assert not hasattr(metadata, "spectrum_mode")


def test_instrument_user_payload_routes_user_fields_and_rejects_file_fields() -> None:
    user_fields, rejected = normalize_instrument_user_payload(_GROUPED_PAYLOAD)

    assert user_fields["polarity"] == "positive"
    assert user_fields["ionisation_source"] == "MALDI"
    assert user_fields["analyzer"] == "TOF"
    assert user_fields["sample_stabilization"] == "fresh_frozen"
    assert user_fields["solvent"] is None
    # Pixel sizes are file-owned: user-supplied values are ignored.
    assert "acquisition.pixel_size_x_um" in rejected
    assert "acquisition.pixel_size_y_um" in rejected


def test_instrument_metadata_is_authoritative_from_imzml() -> None:
    fake_meta = SimpleNamespace(
        profile_spectrum=True,
        centroid_spectrum=None,
        continuous=True,
        processed=None,
        instrument_model="Bruker solariX",
        pixel_size_x=50,
        pixel_size_y=50,
    )
    fake_data_manager = SimpleNamespace(ms=SimpleNamespace(meta=fake_meta))

    file_fields = extract_instrument_from_imzml(fake_data_manager, allow_inference=False)
    instrument = build_instrument_metadata(
        file_fields=file_fields,
        user_fields={"polarity": "positive", "ionisation_source": "MALDI"},
    )

    assert instrument.spectrum_mode == "profile"
    assert instrument.storage_mode == "continuous"
    assert instrument.instrument == "Bruker solariX"
    assert instrument.pixel_size_x_um == 50.0
    assert instrument.acquisition_mode == "MSI"
    assert instrument.field_provenance["spectrum_mode"] == "imzml"
    assert instrument.field_provenance["storage_mode"] == "imzml"
    # User fields fill what the file cannot provide.
    assert instrument.polarity == "positive"
    assert instrument.field_provenance["polarity"] == "user"


def test_biological_metadata_rejects_missing_required_fields() -> None:
    try:
        build_biological_metadata_from_mapping(
            {
                "sample": {"sample_id": "Sample-001"},
                "experiment": {},
                "acquisition": {},
                "preparation": {},
                "binding": {"imzml_file_name": "mouse_brain.imzML"},
            }
        )
    except BiologicalMetadataValidationError as exc:
        assert "sample.organism" in str(exc)
        assert "sample.organism_part" in str(exc)
    else:
        raise AssertionError("Expected BiologicalMetadataValidationError for missing fields.")


def test_biological_metadata_rejects_old_flat_schema() -> None:
    try:
        build_biological_metadata_from_mapping(
            {
                "sample_id": "Sample-001",
                "organism": "Mus musculus",
                "organism_part": "brain",
            }
        )
    except BiologicalMetadataValidationError as exc:
        assert "grouped JSON schema" in str(exc)
    else:
        raise AssertionError("Expected BiologicalMetadataValidationError for old flat schema.")


def test_biological_metadata_rejects_binding_mismatch() -> None:
    try:
        build_biological_metadata_from_mapping(
            {
                "sample": {
                    "sample_id": "Sample-001",
                    "organism": "Homo sapiens",
                    "organism_part": "liver",
                },
                "experiment": {"polarity": "negative"},
                "acquisition": {},
                "preparation": {"prep_method": "cryosection"},
                "binding": {"imzml_file_name": "other.imzML"},
            },
            imzml_path="C:/data/real.imzML",
        )
    except BiologicalMetadataValidationError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Expected BiologicalMetadataValidationError for binding mismatch.")


def test_biological_metadata_template_contains_user_fields_only() -> None:
    template = build_biological_metadata_template()

    assert template["schema_version"]
    assert template["sample"]["sample_id"] == ""
    assert template["experiment"]["polarity"] == "unknown"
    assert "analyzer" in template["experiment"]
    assert template["binding"]["imzml_file_name"] == ""
    # File-owned instrument fields are intentionally absent from the template.
    assert "acquisition" not in template
    assert "spectrum_mode" not in template["experiment"]
    assert "storage_mode" not in template["experiment"]
