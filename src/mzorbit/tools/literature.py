"""Literature search over PubMed via NCBI E-utilities.

this tool returns papers and
their **abstracts** so the *model* can read them and extract the compounds /
metabolites a topic is associated with. It deliberately stops at compound
*names* — it never guesses m/z.

Turning a name into an m/z is Stage B and must stay deterministic: resolve the
name to a molecular formula + monoisotopic mass (PubChem/HMDB), apply adduct
rules ([M+H]+, [M-H]-, [M+Na]+ ...), then match the theoretical m/z against the
dataset's real axis (``profile_mass_axis``) within a ppm tolerance. Do not let
the model do that arithmetic in its head.

Uses only the standard library (urllib + ElementTree) so it adds no new
dependency to the MCP server. NCBI etiquette is honoured: every request carries
``tool`` and ``email`` params, and an optional ``NCBI_API_KEY`` env var raises
the rate limit from 3 to 10 requests/second.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from datetime import date
import json
import logging
import os
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_TIMEOUT = 30  # seconds per HTTP request
_MAX_RETMAX = 50  # hard cap so an agent can't pull hundreds of abstracts at once
_DEFAULT_LOOKBACK_YEARS = 10


def _default_publication_date_window(today: date | None = None) -> tuple[str, str]:
    """Return an exact ten-year PubMed publication-date window ending today."""
    end = today or date.today()
    try:
        start = end.replace(year=end.year - _DEFAULT_LOOKBACK_YEARS)
    except ValueError:
        # February 29 has no counterpart in most years.
        start = end.replace(year=end.year - _DEFAULT_LOOKBACK_YEARS, day=28)
    return start.strftime("%Y/%m/%d"), end.strftime("%Y/%m/%d")


def _shared_params() -> dict[str, str]:
    """NCBI-etiquette params (tool + email, plus api_key when configured)."""
    params = {
        "tool": "mzorbit",
        "email": os.environ.get("NCBI_EMAIL", "mzorbit@example.com"),
    }
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    return params


def _http_get(endpoint: str, params: dict[str, str]) -> bytes:
    """GET ``<eutils>/<endpoint>?<params>`` and return the raw response body."""
    url = f"{_EUTILS}/{endpoint}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": "mzorbit/pubmed-tool"})
    with urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - fixed NCBI host
        return resp.read()


def _esearch(query: str, retmax: int, mindate: str | None, maxdate: str | None) -> tuple[list[str], int]:
    """Return (PMID list, total-hit count) for ``query``."""
    params = {
        **_shared_params(),
        "db": "pubmed",
        "term": query,
        "retmax": str(retmax),
        "retmode": "json",
        "sort": "relevance",
    }
    if mindate or maxdate:
        params["datetype"] = "pdat"
        params["mindate"] = mindate or "1900"
        params["maxdate"] = maxdate or "3000"
    payload = json.loads(_http_get("esearch.fcgi", params).decode("utf-8"))
    result = payload.get("esearchresult", {})
    idlist = [str(pmid) for pmid in result.get("idlist", [])]
    try:
        count = int(result.get("count", 0))
    except (TypeError, ValueError):
        count = len(idlist)
    return idlist, count


def _text(node: ET.Element | None) -> str:
    """Flatten an element's text, including nested markup (<i>, <sub>, ...)."""
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def _parse_abstract(article: ET.Element, include_abstract: bool) -> str | None:
    """Join the (possibly section-labelled) AbstractText nodes into one string."""
    if not include_abstract:
        return None
    abstract = article.find(".//Abstract")
    if abstract is None:
        return None
    parts: list[str] = []
    for chunk in abstract.findall("AbstractText"):
        text = _text(chunk)
        if not text:
            continue
        label = chunk.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts) or None


def _parse_authors(article: ET.Element) -> list[str]:
    """Return author display names ('Lastname AB'), collective names included."""
    authors: list[str] = []
    for author in article.findall(".//AuthorList/Author"):
        last = author.findtext("LastName")
        initials = author.findtext("Initials")
        collective = author.findtext("CollectiveName")
        if last:
            authors.append(f"{last} {initials}".strip() if initials else last)
        elif collective:
            authors.append(collective.strip())
    return authors


def _parse_year(article: ET.Element) -> str | None:
    """Best-effort publication year from PubDate (Year or MedlineDate prefix)."""
    pubdate = article.find(".//Article/Journal/JournalIssue/PubDate")
    if pubdate is None:
        return None
    year = pubdate.findtext("Year")
    if year:
        return year
    medline = pubdate.findtext("MedlineDate")  # e.g. "2015 Jan-Feb"
    return medline.split()[0][:4] if medline else None


def _parse_doi(article: ET.Element) -> str | None:
    """Extract the DOI from ArticleId or ELocationID entries, if present."""
    for aid in article.findall(".//ArticleIdList/ArticleId"):
        if aid.get("IdType") == "doi" and aid.text:
            return aid.text.strip()
    for loc in article.findall(".//ELocationID"):
        if loc.get("EIdType") == "doi" and loc.text:
            return loc.text.strip()
    return None


def _parse_article(article: ET.Element, include_abstract: bool) -> dict[str, object]:
    """Turn one <PubmedArticle> element into a compact JSON-safe record."""
    pmid = article.findtext(".//MedlineCitation/PMID")
    return {
        "pmid": pmid,
        "title": _text(article.find(".//Article/ArticleTitle")) or None,
        "abstract": _parse_abstract(article, include_abstract),
        "authors": _parse_authors(article),
        "journal": _text(article.find(".//Article/Journal/Title")) or None,
        "year": _parse_year(article),
        "doi": _parse_doi(article),
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
    }


def _efetch_articles(pmids: list[str], include_abstract: bool) -> list[dict[str, object]]:
    """Fetch full records (title/abstract/authors/...) for the given PMIDs."""
    params = {
        **_shared_params(),
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
    }
    root = ET.fromstring(_http_get("efetch.fcgi", params))
    return [_parse_article(a, include_abstract) for a in root.findall(".//PubmedArticle")]


def search_pubmed(
    query: str,
    retmax: int = 50,
    mindate: str | None = None,
    maxdate: str | None = None,
    include_abstract: bool = True,
) -> ToolResult:
    """Search PubMed and return papers with abstracts (Stage A of name->m/z).

    Args:
        query: PubMed query, e.g. ``"PM2.5 exposure metabolomics"`` (Entrez
            field tags and boolean operators are supported).
        retmax: Max papers to return (1..50); defaults to 50 and is relevance-sorted.
        mindate/maxdate: Optional publication-date bounds. When both are omitted,
            the exact ten-year window ending today is used.
        include_abstract: Set False to skip abstract text (metadata only).
    """
    tool_name = "search_pubmed"
    query = (query or "").strip()
    if not query:
        return ToolResult.failure(tool_name, "Empty query; provide PubMed search terms.")
    retmax = max(1, min(int(retmax), _MAX_RETMAX))
    if not mindate and not maxdate:
        mindate, maxdate = _default_publication_date_window()
    else:
        # Keep one-sided explicit ranges consistent with the bounds sent to NCBI.
        mindate = mindate or "1900"
        maxdate = maxdate or "3000"

    try:
        pmids, total = _esearch(query, retmax, mindate, maxdate)
    except Exception as exc:  # noqa: BLE001 - report any network/parse failure to the agent
        logger.warning("PubMed esearch failed: %s", exc)
        return ToolResult.failure(tool_name, f"PubMed search failed: {exc}", errors=[str(exc)])

    if not pmids:
        return ToolResult.success(
            tool_name,
            f"No PubMed articles matched '{query}'. Try broader or different terms.",
            details={
                "query": query,
                "mindate": mindate,
                "maxdate": maxdate,
                "total_found": 0,
                "returned": 0,
                "articles": [],
            },
        )

    if "NCBI_API_KEY" not in os.environ:
        time.sleep(0.34)  # stay under the keyless 3 req/s limit across esearch+efetch

    try:
        articles = _efetch_articles(pmids, include_abstract)
    except Exception as exc:  # noqa: BLE001
        logger.warning("PubMed efetch failed: %s", exc)
        return ToolResult.failure(tool_name, f"Fetching abstracts failed: {exc}", errors=[str(exc)])

    message = (
        f"Found {total} PubMed hits for '{query}' from {mindate} to {maxdate}; "
        f"returning {len(articles)}. "
        "Read the abstracts and extract the compounds/metabolites associated with the topic. "
        "To reach m/z, resolve each name to a formula + monoisotopic mass and apply adduct "
        "rules (Stage B) — do not guess the mass yourself."
    )
    return ToolResult.success(
        tool_name,
        message,
        details={
            "query": query,
            "mindate": mindate,
            "maxdate": maxdate,
            "total_found": total,
            "returned": len(articles),
            "articles": articles,
        },
    )
