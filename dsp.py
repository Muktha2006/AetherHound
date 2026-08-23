"""
dsp.py
------
Signal-processing pipeline: raw window -> feature vector.

This is deliberately hardware-agnostic: it doesn't care whether the samples
came from simulate.py or a real RTL-SDR/mic, just that it gets a 1-D
float array and a sample rate.

Features per window (kept interpretable on purpose, so the CLI can tell you
*why* something was flagged, not just that it was):
  - power in a set of fixed sub-bands (band energy fingerprint)
  - spectral entropy (how "noise-like" vs "tonal/structured" the spectrum is)
  - peak-to-average power ratio (narrowband spikes stand out)
  - burstiness (variance of short-time energy -> on/off keying shows up here)
"""

import numpy as np
from scipy.signal import welch


def compute_psd(signal, fs, nperseg=1024):
    freqs, psd = welch(signal, fs=fs, nperseg=min(nperseg, len(signal)))
    return freqs, psd


def band_powers(freqs, psd, bands):
    """bands: list of (f_lo, f_hi) tuples. Returns list of summed power per band."""
    powers = []
    for f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        powers.append(float(psd[mask].sum()) if mask.any() else 0.0)
    return powers


def spectral_entropy(psd):
    p = psd / (psd.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def peak_to_average(psd):
    return float(psd.max() / (psd.mean() + 1e-12))


def burstiness(signal, fs, win_ms=10):
    """Variance of short-time energy, normalized. High = on/off keyed signal present."""
    win = max(1, int(fs * win_ms / 1000))
    n_wins = len(signal) // win
    if n_wins < 2:
        return 0.0
    trimmed = signal[: n_wins * win].reshape(n_wins, win)
    energy = (trimmed ** 2).mean(axis=1)
    return float(energy.std() / (energy.mean() + 1e-12))


def make_bands(fs, n_bands=8, f_max=None):
    """Evenly spaced sub-bands from 0 to f_max (default: Nyquist)."""
    f_max = f_max or fs / 2
    edges = np.linspace(0, f_max, n_bands + 1)
    return list(zip(edges[:-1], edges[1:]))


def extract_features(signal, fs, bands):
    freqs, psd = compute_psd(signal, fs)
    feats = band_powers(freqs, psd, bands)
    feats.append(spectral_entropy(psd))
    feats.append(peak_to_average(psd))
    feats.append(burstiness(signal, fs))
    return np.array(feats, dtype=float)


FEATURE_NAMES_SUFFIX = ["spectral_entropy", "peak_to_avg", "burstiness"]


def feature_names(bands):
    band_names = [f"band_{lo/1000:.0f}-{hi/1000:.0f}kHz" for lo, hi in bands]
    return band_names + FEATURE_NAMES_SUFFIX
