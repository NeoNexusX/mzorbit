"""Stage B tools: compound name -> neutral mass -> adduct m/z -> dataset match.

Two tools split at the network / deterministic boundary:

* ``resolve_compound_mass`` — names -> molecular formula + monoisotopic mass via
  PubChem (fallible network I/O; the model can retry synonyms/CIDs on a miss).
* ``annotate_adducts`` — masses + polarity/ion-source -> theoretical adduct m/z,
  and (when an imzML is given) the closest peak on the dataset's real axis. Pure
  deterministic chemistry; the model never computes an m/z itself.

The dataset is assumed to be **centroid** (peak-picked). If ``annotate_adducts``
is pointed at *profile* data it does not fake a match — it returns
``needs_user_input`` and tells the model to have the user run preprocessing
(peak picking) first.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from mzorbit.analysis import (
    adducts_for,
    annotate_compound,
    observed_mz_pool,
    representation_of,
)

from mzorbit.core.acquisition import assemble_facts
from mzorbit.core.cache import read_block
from mzorbit.core.dataset import open_dataset
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

_PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_TIMEOUT = 30
_MAX_COMPOUNDS = 50  # guard against an agent resolving/annotating hundreds at once
_PROPS = "MolecularFormula,MonoisotopicMass,ExactMass,IUPACName"


# --------------------------------------------------------------------------
# Tool 1: name -> neutral chemistry (PubChem)
# --------------------------------------------------------------------------


def _pubchem_lookup(name: str, namespace: str) -> dict[str, object] | None:
    """Return a compound record for ``name`` or None if PubChem has no match."""
    url = f"{_PUBCHEM}/compound/{namespace}/{quote(str(name), safe='')}/property/{_PROPS}/JSON"
    req = Request(url, headers={"User-Agent": "mzorbit/annotation-tool"})
    try:
        with urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - fixed PubChem host
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    props = payload.get("PropertyTable", {}).get("Properties", [])
    if not props:
        return None
    row = props[0]
    mass = row.get("MonoisotopicMass")
    return {
        "name": name,
        "cid": row.get("CID"),
        "molecular_formula": row.get("MolecularFormula"),
        "iupac_name": row.get("IUPACName"),
        "monoisotopic_mass": float(mass) if mass not in (None, "") else None,
    }


def resolve_compound_mass(names: list, namespace: str = "name") -> ToolResult:
    """Resolve compound names to formula + monoisotopic mass via PubChem.

    Args:
        names: JSON array of compound names (or the values for ``namespace``),
            e.g. ``["malondialdehyde", "8-isoprostane"]``.
        namespace: PubChem input namespace: 'name' (default), 'cid', 'smiles',
            or 'inchikey'.
    """
    tool_name = "resolve_compound_mass"
    if isinstance(names, str):
        names = [names]
    names = [str(n).strip() for n in (names or []) if str(n).strip()]
    if not names:
        return ToolResult.failure(tool_name, "Provide at least one compound name.")
    names = names[:_MAX_COMPOUNDS]

    resolved: list[dict[str, object]] = []
    unresolved: list[str] = []
    warnings: list[str] = []
    for i, name in enumerate(names):
        try:
            record = _pubchem_lookup(name, namespace)
        except (HTTPError, URLError, ValueError) as exc:
            logger.warning("PubChem lookup failed for %r: %s", name, exc)
            unresolved.append(name)
            warnings.append(f"{name}: lookup error ({exc})")
            continue
        if record is None or record.get("monoisotopic_mass") is None:
            unresolved.append(name)
        else:
            resolved.append(record)
        if i + 1 < len(names):
            time.sleep(0.2)  # PubChem asks for <= 5 requests/second

    message = (
        f"Resolved {len(resolved)}/{len(names)} compounds. "
        "Pass the resolved records (name + monoisotopic_mass) to annotate_adducts."
    )
    if unresolved:
        message += (
            f" Unresolved: {', '.join(unresolved)} — try a synonym, IUPAC name, "
            "or a PubChem CID (namespace='cid')."
        )
    return ToolResult.success(
        tool_name,
        message,
        details={
            "resolved": resolved,
            "unresolved": unresolved,
            "n_resolved": len(resolved),
            "n_requested": len(names),
        },
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Tool 2: neutral mass + polarity/source -> adduct m/z, matched to the dataset
# --------------------------------------------------------------------------


def _clean_compounds(compounds: list) -> tuple[list[tuple[str, float]], list[str]]:
    """Return ([(name, mass), ...], warnings) from the caller's compound list."""
    cleaned: list[tuple[str, float]] = []
    warnings: list[str] = []
    for entry in compounds or []:
        if not isinstance(entry, dict):
            warnings.append(f"Skipped non-object compound entry: {entry!r}")
            continue
        name = str(entry.get("name") or entry.get("compound") or "?")
        mass = entry.get("monoisotopic_mass", entry.get("mass"))
        try:
            mass = float(mass)
        except (TypeError, ValueError):
            warnings.append(f"{name}: missing/invalid monoisotopic_mass, skipped.")
            continue
        cleaned.append((name, mass))
    return cleaned, warnings


def _resolve_polarity(polarity: str | None, imzml_path: str | None) -> tuple[str, str]:
    """Return (polarity, source); 'auto' uses the dataset's recorded/detected polarity."""
    if polarity not in (None, "", "auto"):
        return polarity, "caller"
    if imzml_path:
        facts = assemble_facts(
            imzml_path, SimpleNamespace(analyzer=None, source=None), recorded=read_block(imzml_path, "acquisition")
        )
        if facts.get("polarity") in ("positive", "negative"):
            return facts["polarity"], str(facts.get("polarity_source"))
    return "both", "unknown polarity: both considered"


def annotate_adducts(
    compounds: list,
    polarity: str = "auto",
    ion_source: str | None = None,
    imzml_path: str | None = None,
    ppm_tol: float = 100.0,
    sample_size: int = 100,
) -> ToolResult:
    """Compute adduct m/z for compounds and match them to a centroid dataset.

    Args:
        compounds: JSON array of ``{"name", "monoisotopic_mass"}`` records
            (the output of resolve_compound_mass).
        polarity: 'auto' (default: the dataset's recorded/detected polarity,
            else both), 'positive', 'negative', or 'both'. Determines which
            adducts are considered.
        ion_source: 'MALDI' / 'ESI' / 'DESI' to widen the adduct set; None keeps
            only the defaults [M+H]+ / [M-H]-.
        imzml_path: Optional centroid imzML. When given, each theoretical m/z is
            matched to the nearest real peak and the closest adduct is chosen —
            the nearest peak is always taken, even beyond ppm_tol.
        ppm_tol: ppm tolerance used only to flag whether each nearest match is
            within tolerance (within_tol); it does not gate matching (default 100).
            Treat within_tol matches as present in the dataset; beyond ppm_tol the
            nearest peak is still returned but the compound is likely absent.
        sample_size: Spectra sampled to pool observed peaks (per-spectrum data).
    """
    tool_name = "annotate_adducts"
    if isinstance(compounds, str):
        try:
            compounds = json.loads(compounds)
        except json.JSONDecodeError as exc:
            return ToolResult.failure(tool_name, f"compounds must be JSON: {exc}")

    cleaned, warnings = _clean_compounds(compounds)
    if not cleaned:
        return ToolResult.failure(
            tool_name,
            "No usable compounds (need name + monoisotopic_mass).",
            warnings=warnings,
        )

    polarity, polarity_source = _resolve_polarity(polarity, imzml_path)
    try:
        adducts = adducts_for(polarity, ion_source)
    except ValueError as exc:
        return ToolResult.failure(tool_name, str(exc))
    if not adducts:
        return ToolResult.failure(
            tool_name, f"No adducts for polarity={polarity!r}, ion_source={ion_source!r}."
        )

    observed = None
    representation = None
    if imzml_path:
        try:
            with open_dataset(imzml_path) as dm:
                representation = representation_of(dm)
                if representation == "profile":
                    # Assume centroid by default; profile data must be peak-picked first.
                    return ToolResult.success(
                        tool_name,
                        "Dataset is profile (not peak-picked), so adduct m/z cannot be "
                        "matched to real peaks. Ask the user to run the preprocessing "
                        "(peak-picking) workflow, then call annotate_adducts on the "
                        "processed centroid output.",
                        imzml_path,
                        details={
                            "representation": "profile",
                            "needs_user_input": True,
                            "matched": False,
                        },
                        warnings=warnings,
                    )
                observed = observed_mz_pool(dm, sample_size=sample_size)
        except Exception as exc:  # noqa: BLE001 - surface dataset errors to the agent
            logger.warning("annotate_adducts could not read %s: %s", imzml_path, exc)
            return ToolResult.failure(
                tool_name, f"Could not read dataset: {exc}", imzml_path, errors=[str(exc)]
            )
        if representation is None:
            warnings.append("Representation unknown; assuming centroid as instructed.")

    annotations = [
        asdict(annotate_compound(name, mass, adducts, observed, ppm_tol))
        for name, mass in cleaned
    ]
    n_matched = sum(1 for a in annotations if a["best_adduct"] is not None)
    n_within_tol = sum(1 for a in annotations if a["best_within_tol"])

    if observed is None:
        message = (
            f"Computed adduct m/z for {len(annotations)} compounds "
            f"(polarity={polarity}, source={ion_source or 'default'}). "
            "Pass imzml_path to match them against the dataset's real peaks."
        )
    else:
        message = (
            f"Matched all {n_matched}/{len(annotations)} compounds to their nearest "
            f"dataset peak ({n_within_tol} within {ppm_tol} ppm). Treat within_tol "
            "matches as present; the rest are the closest available peak but likely "
            "absent - check each best_ppm. Use each best_mz with "
            "render_ion_images / score_ion_structure to inspect spatial distribution."
        )
    return ToolResult.success(
        tool_name,
        message,
        imzml_path,
        details={
            "polarity": polarity,
            "polarity_source": polarity_source,
            "ion_source": ion_source,
            "adducts_considered": [a.name for a in adducts],
            "ppm_tol": ppm_tol,
            "representation": representation,
            "matched": observed is not None,
            "n_matched": n_matched,
            "n_within_tol": n_within_tol,
            "annotations": annotations,
        },
        warnings=warnings,
    )
