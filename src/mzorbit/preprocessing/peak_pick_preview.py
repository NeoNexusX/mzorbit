"""Preview peak picking on a sample: picked peaks over the raw trace, plus checks.

Peak picking should keep every candidate peak; screening out noise is the job
of peak_align's min_frequency and the peak-list filters afterwards. So the
parameters are only questioned on two clear problems:

* window check — the local-maximum window must not exceed MassFlow's default
  (a wider one keeps fewer candidates) and must stay within
  ``SAFE_PICK_RADIUS_FWHM`` of the narrowest peaks' FWHM (measured on the same
  sample, after the accepted steps), or it can hide a resolved neighbour; then
  the widest safe width is suggested and the narrow peaks get a close-up;
* noise check — a noise estimate of zero (e.g. zero-filled bins) voids the SNR
  test, so every positive local maximum is picked.

The SNR sweep and the share of weak picks describe the picks; they are not
reasons to raise ``snr``.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from massflow.module.spectrum import Spectrum
from massflow.preprocess.helper.est_noise_helper import estimator
from massflow.tools.funs import lengths_to_offsets
from massflow.tools.plot import plot_spectrum
from mzorbit.core.acquisition import (
    DEFAULT_PICK_WIDTH,
    SAFE_PICK_RADIUS_FWHM,
    estimate_peak_shape,
    pick_width,
)
from mzorbit.preprocessing.planning.apply import apply_preview_step
from mzorbit.preprocessing.planning.executor import apply_accepted_chain
from mzorbit.preprocessing.planning.measure import per_spectrum_snr
from mzorbit.preprocessing.planning.sampling import VerificationSample, load_verification_sample
from mzorbit.preprocessing.spectrum_preview import select_representative

DEFAULT_SNR_SWEEP: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0)
# Share of sampled spectra with a zero noise estimate that counts as a problem.
ZERO_NOISE_SHARE = 0.1
# Samples shown in the close-up of the narrowest peaks.
_CLOSEUP_SAMPLES = 80


def _count_stats(lengths: np.ndarray) -> dict[str, float]:
    counts = np.asarray(lengths, dtype=np.float64)
    return {
        "median": float(np.median(counts)),
        "p10": float(np.percentile(counts, 10)),
        "p90": float(np.percentile(counts, 90)),
        "min": float(counts.min()),
        "max": float(counts.max()),
        "empty_spectra": int(np.count_nonzero(counts == 0)),
    }


def _spectrum(sample: VerificationSample, index: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = lengths_to_offsets(np.asarray(sample.lengths, dtype=np.int64))
    a, b = int(offsets[index]), int(offsets[index + 1])
    mz = np.asarray(sample.mz_data, dtype=np.float64)
    mz_i = mz if (sample.is_continuous and mz.size == b - a) else mz[a:b]
    return mz_i, np.asarray(sample.intensity, dtype=np.float64)[a:b]


def window_check(sample: VerificationSample, params: dict[str, Any]) -> dict[str, Any]:
    """Is ``params["width"]`` wider than MassFlow's default, or than the narrowest peaks allow?

    The safe width is the widest one up to the default whose radius stays
    within SAFE_PICK_RADIUS_FWHM of the narrowest peaks' FWHM.
    """
    width = int(params.get("width", DEFAULT_PICK_WIDTH))
    shape = estimate_peak_shape(
        sample.mz_data, sample.intensity, sample.lengths, is_continuous=sample.is_continuous
    )
    check: dict[str, Any] = {"width": width}
    hides = False
    if shape:
        narrow, near = shape["narrow_points_per_fwhm"], shape["narrow_peak_mz"]
        safe = pick_width(narrow, start=min(width, DEFAULT_PICK_WIDTH))
        hides = width // 2 >= SAFE_PICK_RADIUS_FWHM * narrow
        check.update(narrow_points_per_fwhm=narrow, narrow_peak_mz=near)
        reach = (
            f"±{width // 2} samples vs {SAFE_PICK_RADIUS_FWHM:g} FWHM of the narrowest peaks "
            f"(~{narrow:g} samples per FWHM near m/z {near:g})"
        )
    else:
        safe = min(width, DEFAULT_PICK_WIDTH)
    check["safe_width"] = safe
    if safe < width and hides:
        check.update(status="too_wide", basis=f"{reach}: the window can hide a resolved neighbour; width {safe} cannot")
    elif safe < width:
        check.update(
            status="too_wide",
            basis=f"width {width} is wider than MassFlow's default {DEFAULT_PICK_WIDTH}: it keeps one candidate "
            f"per ±{width // 2} samples and so fewer small peaks; use width {safe} unless there is evidence "
            "for a wider window",
        )
    elif not shape:
        check.update(status="unmeasured", basis="no clean peak shape on the sample to check against")
    elif hides:
        check.update(status="ok", basis=f"{reach}: already the smallest window")
    else:
        check.update(status="ok", basis=f"{reach}: the window cannot hide a resolved neighbour")
    return check


def noise_check(sample: VerificationSample, params: dict[str, Any]) -> dict[str, Any]:
    """Share of spectra whose noise estimate is zero, so the SNR test passes every positive maximum."""
    snr = float(params.get("snr", 2.0))
    if not (np.isfinite(snr) and snr > 0):
        return {"status": "snr_off", "zero_noise_spectra_fraction": None}
    intensity = np.asarray(sample.intensity, dtype=np.float64)
    lengths = np.asarray(sample.lengths, dtype=np.int64)
    # The same estimator call MassFlow's peak picker makes.
    noise = np.asarray(
        estimator(
            intensity=intensity,
            lengths=lengths,
            nbins=int(params.get("nbins", 1)),
            overlap=float(params.get("overlap", 0.5)),
            dynamic=False,
            method=str(params.get("method", "mad")),
            denoise_method="gaussian_numba",
        ),
        dtype=np.float64,
    )
    offsets = lengths_to_offsets(lengths)
    collapsed = counted = 0
    for i in range(lengths.size):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b <= a or not np.any(intensity[a:b] > 0):
            continue  # nothing positive to pick
        counted += 1
        collapsed += int(np.mean(noise[a:b] <= 0) > 0.5)
    share = collapsed / counted if counted else 0.0
    check = {"zero_noise_spectra_fraction": round(share, 3)}
    if share >= ZERO_NOISE_SHARE:
        check.update(
            status="collapsed",
            basis=f"the noise estimate is zero in {share:.0%} of spectra (often zero-filled bins): "
            "there the SNR test passes every positive local maximum",
        )
    else:
        check.update(status="ok")
    return check


def render_peak_pick_previews(
    dm: Any,
    output_dir: str | Path,
    *,
    params: dict[str, Any],
    accepted_steps: Sequence[dict[str, Any]] = (),
    sample_size: int = 128,
    seed: int = 0,
    mz_windows: Sequence[float] = (10.0, 50.0),
    snr_sweep: Sequence[float] = DEFAULT_SNR_SWEEP,
    dpi: int = 150,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Pick peaks on a sample (after the accepted chain); return image paths and stats."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = load_verification_sample(dm, sample_size=sample_size, seed=seed)
    before = apply_accepted_chain(dm, sample, list(accepted_steps), "peak_pick")
    picked = apply_preview_step(dm, before, "peak_pick", params)

    sweep = []
    for snr in snr_sweep:
        swept = apply_preview_step(dm, before, "peak_pick", {**params, "snr": float(snr)})
        sweep.append({"snr": float(snr), "median_peaks_per_spectrum": float(np.median(swept.lengths))})

    window = window_check(before, params)
    noise = noise_check(before, params)
    suggested = None
    safe_picked = None
    if window["status"] == "too_wide":
        suggested = {**params, "width": window["safe_width"]}
        safe_picked = apply_preview_step(dm, before, "peak_pick", suggested)
        window["peaks_per_spectrum_at_safe_width"] = float(np.median(safe_picked.lengths))
        window["basis"] += (
            f" (median {np.median(picked.lengths):.0f} picks per spectrum at width {window['width']} vs "
            f"{window['peaks_per_spectrum_at_safe_width']:.0f} at width {window['safe_width']})"
        )
    problems = [check["basis"] for check in (window, noise) if check["status"] in ("too_wide", "collapsed")]

    paths: dict[str, Path] = {}
    levels = per_spectrum_snr(before)
    names = ["noisiest", "typical", "cleanest"]
    for name, index in zip(names, select_representative(levels, len(names))):
        raw_mz, raw_int = _spectrum(before, index)
        pick_mz, pick_int = _spectrum(picked, index)
        if raw_int.size == 0:
            continue
        center = float(raw_mz[int(np.argmax(raw_int))])
        views = [(f"{float(w):g}mz", center, float(w) / 2.0, pick_mz, pick_int) for w in mz_windows]
        if safe_picked is not None and "narrow_peak_mz" in window and raw_mz.size > 1:
            # Close-up of the narrowest peaks, picked with the safe width.
            near = float(window["narrow_peak_mz"])
            at = int(np.clip(np.searchsorted(raw_mz, near), 1, raw_mz.size - 1))
            half = _CLOSEUP_SAMPLES / 2.0 * float(raw_mz[at] - raw_mz[at - 1])
            safe_mz, safe_int = _spectrum(safe_picked, index)
            views.append((f"narrow_width{window['safe_width']}", near, half, safe_mz, safe_int))
        for label, middle, half, stem_mz, stem_int in views:
            path = out_dir / f"peak_pick_{label}_{name}.png"
            plot_spectrum(
                base=Spectrum(mz_list=raw_mz, intensity=raw_int, coordinate=[int(index), 0, 0]),
                target=Spectrum(mz_list=stem_mz, intensity=stem_int, coordinate=[int(index), 0, 0]),
                overlay=True,
                plot_mode=["line", "stem"],
                save_path=str(path),
                dpi=dpi,
                figsize=(14, 4),
                mz_range=(middle - half, middle + half),
                metrics_box=False,
            )
            paths[f"{label}_{name}"] = path

    # Share of picks below 1% of their spectrum's tallest point: describes the
    # dynamic range of the picks (small real peaks included), not a problem.
    weak = []
    pick_offsets = lengths_to_offsets(np.asarray(picked.lengths, dtype=np.int64))
    raw_offsets = lengths_to_offsets(np.asarray(before.lengths, dtype=np.int64))
    for i in range(int(picked.lengths.size)):
        heights = np.asarray(picked.intensity[pick_offsets[i]:pick_offsets[i + 1]], dtype=np.float64)
        top = float(np.max(before.intensity[raw_offsets[i]:raw_offsets[i + 1]], initial=0.0))
        if heights.size and top > 0:
            weak.append(float(np.mean(heights < 0.01 * top)))

    stats = {
        "peaks_per_spectrum": _count_stats(picked.lengths),
        "weak_pick_fraction": round(float(np.median(weak)), 3) if weak else None,
        "raw_points_per_spectrum": float(np.median(before.lengths)),
        "snr_sweep": sweep,
        "window_check": window,
        "noise_check": noise,
        "problems": problems,
        "suggested_params": suggested,
        "n_spectra_sampled": int(picked.lengths.size),
    }
    return paths, stats
