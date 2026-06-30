from mzorbit.features.metadata.biological import (
    build_biological_metadata_from_mapping,
    build_biological_metadata_template,
)
from mzorbit.features.metadata.models import BiologicalMetadataValidationError


_BIOLOGICAL_PAYLOAD = {
    "sample": {
        "sample_id": "Sample-001",
        "organism": "Mus musculus",
        "organism_part": "brain",
        "tissue_region": "cortex",
        "sample_type": "fresh frozen",
        "condition": "control",
        "group_label": "group-a",
    },
    "preparation": {
        "prepMethod": "MALDI matrix spray",
        "sample_stabilization": "fresh_frozen",
    },
    "binding": {"imzml_file_name": "mouse_brain.imzML"},
    "operator": "alice",
}


def test_biological_metadata_keeps_only_human_fields() -> None:
    metadata = build_biological_metadata_from_mapping(
        _BIOLOGICAL_PAYLOAD, imzml_path="C:/data/mouse_brain.imzML"
    )

    assert metadata.sample_id == "Sample-001"
    assert metadata.sample_type == "fresh_frozen"
    assert metadata.organism == "Mus musculus"
    assert metadata.organism_part == "brain"
    assert metadata.prep_method == "MALDI matrix spray"
    assert metadata.binding is not None
    assert metadata.binding.imzml_file_name == "mouse_brain.imzML"
    assert metadata.additional_fields == {
        "preparation": {"sample_stabilization": "fresh_frozen"},
        "operator": "alice",
    }
    # Instrument fields no longer live on biological metadata.
    assert not hasattr(metadata, "polarity")
    assert not hasattr(metadata, "spectrum_mode")


def test_biological_metadata_rejects_missing_required_fields() -> None:
    try:
        build_biological_metadata_from_mapping(
            {
                "sample": {"sample_id": "Sample-001"},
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
                "preparation": {"prep_method": "cryosection"},
                "binding": {"imzml_file_name": "other.imzML"},
            },
            imzml_path="C:/data/real.imzML",
        )
    except BiologicalMetadataValidationError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Expected BiologicalMetadataValidationError for binding mismatch.")


def test_biological_metadata_template_has_no_instrument_fields() -> None:
    template = build_biological_metadata_template()

    assert template["sample"]["sample_id"] == ""
    assert template["binding"]["imzml_file_name"] == ""
    assert "experiment" not in template
    assert "acquisition" not in template
    assert "polarity" not in template["preparation"]
