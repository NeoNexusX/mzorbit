"""Collect acquisition facts for an open dataset (file evidence + sidecar + sample)."""
from __future__ import annotations

from typing import Any

from mzorbit.core.acquisition import assemble_facts, sampling_facts
from mzorbit.core.cache import read_block
from mzorbit.preprocessing.planning.sampling import VerificationSample, load_verification_sample


def collect_facts(
    dm: Any,
    imzml_path: str,
    *,
    spectrum_type: str,
    sample: VerificationSample | None = None,
    sample_size: int = 64,
) -> dict[str, Any]:
    """Return the acquisition facts for ``dm`` (see :func:`assemble_facts`).

    Reuses ``sample`` when the caller already loaded one, so planning measures
    peaks and SNR on the same spectra.
    """
    if sample is None:
        sample = load_verification_sample(dm, sample_size=sample_size)
    return assemble_facts(
        imzml_path,
        dm.ms.meta,
        recorded=read_block(imzml_path, "acquisition"),
        sampling=sampling_facts(sample, spectrum_type),
    )
