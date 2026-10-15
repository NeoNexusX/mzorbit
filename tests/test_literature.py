"""Tests for PubMed search defaults and publication-date handling."""

from __future__ import annotations

from datetime import date

from mzorbit.tools import literature


def test_default_publication_date_window_is_exactly_ten_years() -> None:
    assert literature._default_publication_date_window(date(2026, 7, 13)) == (
        "2016/07/13",
        "2026/07/13",
    )


def test_default_publication_date_window_handles_leap_day() -> None:
    assert literature._default_publication_date_window(date(2024, 2, 29)) == (
        "2014/02/28",
        "2024/02/29",
    )


def test_search_defaults_to_50_results_and_recent_ten_years(monkeypatch) -> None:
    observed: dict[str, object] = {}

    monkeypatch.setattr(
        literature,
        "_default_publication_date_window",
        lambda: ("2016/07/13", "2026/07/13"),
    )

    def fake_esearch(query: str, retmax: int, mindate: str | None, maxdate: str | None):
        observed.update(
            query=query,
            retmax=retmax,
            mindate=mindate,
            maxdate=maxdate,
        )
        return ["123"], 1

    monkeypatch.setattr(literature, "_esearch", fake_esearch)
    monkeypatch.setattr(
        literature,
        "_efetch_articles",
        lambda pmids, include_abstract: [{"pmid": pmids[0]}],
    )
    monkeypatch.setattr(literature.time, "sleep", lambda _seconds: None)

    result = literature.search_pubmed("mass spectrometry imaging")

    assert observed == {
        "query": "mass spectrometry imaging",
        "retmax": 50,
        "mindate": "2016/07/13",
        "maxdate": "2026/07/13",
    }
    assert result.ok is True
    assert result.details["mindate"] == "2016/07/13"
    assert result.details["maxdate"] == "2026/07/13"


def test_explicit_date_range_overrides_recent_default(monkeypatch) -> None:
    observed: dict[str, object] = {}

    def fake_esearch(query: str, retmax: int, mindate: str | None, maxdate: str | None):
        observed.update(mindate=mindate, maxdate=maxdate)
        return ["123"], 1

    monkeypatch.setattr(literature, "_esearch", fake_esearch)
    monkeypatch.setattr(
        literature,
        "_efetch_articles",
        lambda pmids, include_abstract: [{"pmid": pmids[0]}],
    )
    monkeypatch.setattr(literature.time, "sleep", lambda _seconds: None)

    literature.search_pubmed("metabolomics", mindate="2018", maxdate="2020")

    assert observed == {"mindate": "2018", "maxdate": "2020"}
