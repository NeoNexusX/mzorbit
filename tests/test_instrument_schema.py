from types import SimpleNamespace

from mzorbit.features.metadata.instrument import build_instrument_metadata, normalize_instrument_user_payload
from mzorbit.data.imzml import extract_instrument_from_imzml


_INSTRUMENT_PAYLOAD = {
    "polarity": "POS",
    "ionisation_source": "MALDI",
    "analyzer": "TOF",
    "sample_stabilization": "fresh_frozen",
    "pixel_size_x_um": 50,
    "pixel_size_y_um": "75",
}


def test_instrument_user_payload_routes_user_fields_and_rejects_file_fields() -> None:
    user_fields, rejected = normalize_instrument_user_payload(_INSTRUMENT_PAYLOAD)

    assert user_fields["polarity"] == "positive"
    assert user_fields["ionisation_source"] == "MALDI"
    assert user_fields["analyzer"] == "TOF"
    assert user_fields["sample_stabilization"] == "fresh_frozen"
    assert user_fields["solvent"] is None
    # Pixel sizes are file-owned: user-supplied values are ignored.
    assert "instrument.pixel_size_x_um" in rejected
    assert "instrument.pixel_size_y_um" in rejected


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
