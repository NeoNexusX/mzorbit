from mzorbit.features.reasoning.evidence import build_unified_evidence


def test_build_unified_evidence_tracks_primary_sources() -> None:
    evidence = build_unified_evidence(
        biological_context={"provided": True, "sample": {"organism_part": "liver"}},
        chemical_context={"provided": False, "top_hits": []},
    )

    assert evidence["primary_sources"] == ["biological"]
    assert evidence["ready_for_integrated_conclusion"] is True
