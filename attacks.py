"""
attacks.py
----------
A registry of covert-channel "attack profiles" used to stress-test the
detector against more than the single easy case in main.py. Each profile
varies one axis that matters for how hard a real covert channel would be to
catch:

  - amplitude       (obvious burst vs. barely-above-noise "stealthy" leak)
  - duty cycle       (always-on vs. a rare "slow drip" of data)
  - frequency behavior (fixed frequency vs. hopping across several bands,
                        which spreads energy thin across the fixed sub-bands
                        dsp.py uses and is the known weak spot noted in the
                        README)

All profiles build on top of simulate.py's benign baseline (thermal noise +
known benign carriers / fan hum) and add a leak signal on top of it, so the
"no attack" characteristics stay identical across profiles -- only the
injected leak differs.

None of this encodes an actual working data-exfiltration protocol (no real
bit-to-symbol payload mapping tied to meaningful data); it only reproduces
the *signal characteristics* -- frequency, timing, amplitude -- that a
detector has to be robust to.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

import simulate


@dataclass
class AttackProfile:
    name: str
    channel: str  # "rf" or "acoustic"
    description: str
    build: Callable  # (duration_s, fs, rng) -> injected leak waveform (same length as baseline)


def _duty_cycle_gate(n, fs, duty_cycle, gate_rate_hz, rng):
    """1/0 gate signal: on `duty_cycle` fraction of the time, in randomly
    placed blocks at roughly `gate_rate_hz` blocks/sec (models a leak that
    isn't perfectly periodic)."""
    block_len = max(1, int(fs / gate_rate_hz))
    n_blocks = n // block_len + 1
    on = rng.random(n_blocks) < duty_cycle
    gate = np.repeat(on.astype(float), block_len)[:n]
    return gate


# ---------------------------------------------------------------------- RF

def _rf_ook(duration_s, fs, rng, freq_hz, amplitude, symbol_rate=200, duty_cycle=1.0):
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
    bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n].astype(float)
    if duty_cycle < 1.0:
        bit_signal *= _duty_cycle_gate(n, fs, duty_cycle, gate_rate_hz=2, rng=rng)
    return amplitude * bit_signal * np.sin(2 * np.pi * freq_hz * t)


def _rf_fsk(duration_s, fs, rng, freq_lo, freq_hi, amplitude, symbol_rate=200):
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
    bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n]
    freq = np.where(bit_signal == 1, freq_hi, freq_lo)
    phase = 2 * np.pi * np.cumsum(freq) / fs
    return amplitude * np.sin(phase)


def _rf_hopping(duration_s, fs, rng, freqs, amplitude, hop_rate_hz=20, symbol_rate=200):
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    hop_len = max(1, int(fs / hop_rate_hz))
    n_hops = n // hop_len + 1
    hop_freqs = rng.choice(freqs, size=n_hops)
    freq_track = np.repeat(hop_freqs, hop_len)[:n]
    bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
    bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n].astype(float)
    phase = 2 * np.pi * np.cumsum(freq_track) / fs
    return amplitude * bit_signal * np.sin(phase)


RF_PROFILES: List[AttackProfile] = [
    AttackProfile(
        "rf_clock_leak_ook", "rf",
        "Fixed-frequency OOK burst, always on (the baseline case from main.py)",
        lambda d, fs, rng: _rf_ook(d, fs, rng, freq_hz=620_000, amplitude=0.15),
    ),
    AttackProfile(
        "rf_stealthy_ook", "rf",
        "Same as above but ~7x weaker amplitude -- near the noise floor",
        lambda d, fs, rng: _rf_ook(d, fs, rng, freq_hz=620_000, amplitude=0.02),
    ),
    AttackProfile(
        "rf_low_duty_cycle", "rf",
        "Same frequency/amplitude, but only transmitting ~8% of the time ('slow drip')",
        lambda d, fs, rng: _rf_ook(d, fs, rng, freq_hz=620_000, amplitude=0.15, duty_cycle=0.08),
    ),
    AttackProfile(
        "rf_fsk", "rf",
        "FSK between two close frequencies instead of OOK on one -- more realistic modulation",
        lambda d, fs, rng: _rf_fsk(d, fs, rng, freq_lo=600_000, freq_hi=640_000, amplitude=0.12),
    ),
    AttackProfile(
        "rf_frequency_hopping", "rf",
        "Leak hops across 6 frequencies spread over the whole band -- spreads energy thin "
        "across multiple sub-bands instead of concentrating in one (known hard case)",
        lambda d, fs, rng: _rf_hopping(
            d, fs, rng,
            freqs=[120_000, 260_000, 410_000, 560_000, 710_000, 860_000],
            amplitude=0.12,
        ),
    ),
]


# ---------------------------------------------------------------- Acoustic

def _acoustic_ook(duration_s, fs, rng, freq_hz, amplitude, symbol_rate=50, duty_cycle=1.0):
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
    bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n].astype(float)
    if duty_cycle < 1.0:
        bit_signal *= _duty_cycle_gate(n, fs, duty_cycle, gate_rate_hz=1, rng=rng)
    return amplitude * bit_signal * np.sin(2 * np.pi * freq_hz * t)


def _acoustic_hopping(duration_s, fs, rng, freqs, amplitude, hop_rate_hz=5, symbol_rate=50):
    n = int(duration_s * fs)
    hop_len = max(1, int(fs / hop_rate_hz))
    n_hops = n // hop_len + 1
    hop_freqs = rng.choice(freqs, size=n_hops)
    freq_track = np.repeat(hop_freqs, hop_len)[:n]
    bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
    bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n].astype(float)
    phase = 2 * np.pi * np.cumsum(freq_track) / fs
    return amplitude * bit_signal * np.sin(phase)


ACOUSTIC_PROFILES: List[AttackProfile] = [
    AttackProfile(
        "acoustic_ultrasonic_ook", "acoustic",
        "Fixed ultrasonic OOK burst (the baseline case from main.py)",
        lambda d, fs, rng: _acoustic_ook(d, fs, rng, freq_hz=19_000, amplitude=0.06),
    ),
    AttackProfile(
        "acoustic_stealthy", "acoustic",
        "Same but ~6x weaker amplitude",
        lambda d, fs, rng: _acoustic_ook(d, fs, rng, freq_hz=19_000, amplitude=0.01),
    ),
    AttackProfile(
        "acoustic_low_duty_cycle", "acoustic",
        "Same frequency/amplitude, transmitting only ~10% of the time",
        lambda d, fs, rng: _acoustic_ook(d, fs, rng, freq_hz=19_000, amplitude=0.06, duty_cycle=0.10),
    ),
    AttackProfile(
        "acoustic_hopping", "acoustic",
        "Hops across 4 ultrasonic frequencies (18-21kHz) instead of one fixed tone",
        lambda d, fs, rng: _acoustic_hopping(
            d, fs, rng, freqs=[18_200, 18_900, 19_600, 20_300], amplitude=0.05,
        ),
    ),
]


# --------------------------------------------------------- Benign stressor

def rf_benign_new_source(duration_s, fs, rng):
    """Not an attack: a new benign device (steady tone, e.g. a new charger or
    monitor) starts up partway through. Used to check what the detector does
    when something legitimately changes but isn't a covert channel -- see
    evaluate.py for how this is scored/labeled."""
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    return 0.05 * np.sin(2 * np.pi * 300_000 * t)


BENIGN_PROFILES: List[AttackProfile] = [
    AttackProfile(
        "rf_benign_new_source", "rf",
        "New benign steady RF source appears (not an attack) -- tests false-positive behavior",
        rf_benign_new_source,
    ),
]


ALL_PROFILES: List[AttackProfile] = RF_PROFILES + ACOUSTIC_PROFILES + BENIGN_PROFILES


def make_window(profile: AttackProfile, duration_s, active: bool, rng):
    """Full window (baseline + leak if active) for a given profile."""
    if profile.channel == "rf":
        base = simulate.generate_rf_window(duration_s, fs=simulate.RF_FS, covert=False, rng=rng)
        fs = simulate.RF_FS
    else:
        base = simulate.generate_acoustic_window(duration_s, fs=simulate.ACOUSTIC_FS, covert=False, rng=rng)
        fs = simulate.ACOUSTIC_FS
    if active:
        base = base + profile.build(duration_s, fs, rng)
    return base, fs
