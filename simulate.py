"""
simulate.py
-----------
Stand-ins for the two hardware front-ends AetherHound will eventually read from:

  - RF front-end   (e.g. RTL-SDR)   -> generate_rf_window()
  - Acoustic front-end (ultrasonic mic) -> generate_acoustic_window()

Each function returns a raw 1-D real-valued signal for a short time window,
exactly like `sdr.read_samples(n)` or `mic_stream.read(n)` would in the real
hardware version. That means swapping simulation for hardware later is a
one-file change (see hardware_io.py stub at the bottom).

Two "worlds" are modeled:
  - baseline / normal   : what the environment looks like with no exfiltration
  - covert-channel present : baseline + an injected leakage signal

Covert channel models included (loosely realistic, not weaponized):
  - RF: bursty narrowband OOK/FSK-like emission riding on top of normal RF noise,
    mimicking clock-harmonic / bus-leakage exfiltration (e.g. "AirHopper"/"GSMem"-
    style research channels), parameterized only by frequency/timing, no actual
    payload encoding scheme is implemented.
  - Acoustic: ultrasonic (18-20kHz) OOK bursts, mimicking speaker-based
    ultrasonic exfiltration research channels.
"""

import numpy as np

RF_FS = 2_000_000        # 2 MHz "SDR" sample rate (simulated)
ACOUSTIC_FS = 96_000      # 96 kHz mic sample rate (covers ultrasonic band)


def _white_noise(n, power=1.0, rng=None):
    rng = rng or np.random.default_rng()
    return rng.normal(0, np.sqrt(power), n)


def generate_rf_window(duration_s, fs=RF_FS, covert=False, rng=None):
    """
    Returns a real-valued RF window of length duration_s*fs.

    Baseline = thermal noise floor + a couple of steady benign carriers
    (representing known WiFi/BT/clock harmonics in the environment) with
    slow amplitude drift.

    If covert=True, adds a bursty narrowband signal at a quasi-fixed
    "leakage" frequency, on/off keyed with irregular but periodic-ish
    timing (the kind of pattern anomaly detection should catch even
    without knowing the exact frequency in advance).
    """
    rng = rng or np.random.default_rng()
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    sig = _white_noise(n, power=0.02, rng=rng)

    # benign steady carriers (e.g. nearby WiFi channel bleed, clock harmonics)
    for f0, amp in [(400_000, 0.05), (750_000, 0.03)]:
        drift = 1 + 0.01 * np.sin(2 * np.pi * 0.5 * t)
        sig += amp * drift * np.sin(2 * np.pi * f0 * t)

    if covert:
        leak_f = 620_000  # unusual, doesn't align with the benign carriers
        symbol_rate = 200  # slow bursty exfil, bits/sec-ish
        bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
        bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n]
        carrier = np.sin(2 * np.pi * leak_f * t)
        sig += 0.15 * bit_signal * carrier

    return sig


def generate_acoustic_window(duration_s, fs=ACOUSTIC_FS, covert=False, rng=None):
    """
    Returns a real-valued acoustic window of length duration_s*fs.

    Baseline = ambient room noise + fan/HVAC hum harmonics (audible band).

    If covert=True, adds ultrasonic (18-20kHz, above normal human hearing
    but within mic + speaker range) OOK bursts, the classic "air-gap speaker
    exfiltration" research pattern.
    """
    rng = rng or np.random.default_rng()
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    sig = _white_noise(n, power=0.01, rng=rng)

    # fan hum + harmonics, mild amplitude wobble
    for f0, amp in [(120, 0.08), (240, 0.03), (360, 0.015)]:
        sig += amp * np.sin(2 * np.pi * f0 * t)

    if covert:
        leak_f = 19_000
        symbol_rate = 50
        bits = rng.integers(0, 2, int(duration_s * symbol_rate) + 1)
        bit_signal = np.repeat(bits, int(fs / symbol_rate))[:n]
        carrier = np.sin(2 * np.pi * leak_f * t)
        sig += 0.06 * bit_signal * carrier

    return sig


# ---------------------------------------------------------------------------
# Hardware swap-in point.
#
# When real hardware is available, replace the two functions above with
# something like:
#
#   from rtlsdr import RtlSdr
#   sdr = RtlSdr()
#   sdr.sample_rate = RF_FS
#   sdr.center_freq = 500_000
#   def read_rf_window(duration_s):
#       return np.real(sdr.read_samples(int(duration_s * RF_FS)))
#
#   import sounddevice as sd
#   def read_acoustic_window(duration_s):
#       return sd.rec(int(duration_s * ACOUSTIC_FS), samplerate=ACOUSTIC_FS,
#                      channels=1, blocking=True).flatten()
#
# main.py only calls a `source.rf_window(duration)` / `source.acoustic_window(duration)`
# interface, so this is the only file that needs to change.
# ---------------------------------------------------------------------------
