"""Comparable, uncalibrated spectral diagnostics for real or modeled signals."""

import numpy as np


def band_profile(signal, sample_rate_hz, band_edges_hz=(0, 1000, 2000, 4000, 8000)):
    """Hann-windowed mean-subtracted squared FFT profile, excluding DC.

    Internal bands are left-inclusive/right-exclusive; the final includes
    its upper edge. Fractions and centroid are relative to the selected
    frequency range, not absolute SPL. Crest factor uses the raw window.
    Reject invalid/zero in-band energy instead of inventing a comparison.
    """
    x = np.asarray(signal, dtype=np.float64)
    edges = tuple(band_edges_hz)
    if (x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all()
            or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        raise ValueError("need a finite one-dimensional signal and positive sample rate")
    if (len(edges) < 2 or not np.isfinite(edges).all() or edges[0] < 0
            or edges[-1] > sample_rate_hz / 2
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError("invalid frequency band edges")
    power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) ** 2
    freq = np.fft.rfftfreq(len(x), 1 / sample_rate_hz)
    valid = (freq > 0) & (freq >= edges[0]) & (freq <= edges[-1])
    total = power[valid].sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("no finite positive energy in selected bands")
    rms = np.sqrt(np.mean(x*x))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("nonfinite or zero signal RMS")
    fractions = {}
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        upper = freq <= hi if i == len(edges)-2 else freq < hi
        fractions[f"{lo:g}_{hi:g}"] = float(power[valid & (freq >= lo) & upper].sum()/total)
    return {
        "centroidHz": float((power[valid]*freq[valid]).sum()/total),
        "crestDb": float(20*np.log10(abs(x).max()/rms)),
        "bandFractions": fractions,
    }
