# AetherHound — Air-Gapped RF & Acoustic Covert-Channel Detector

A defensive tool that learns what "normal" RF and acoustic activity looks like
near an air-gapped system, then flags deviations that could indicate a covert
exfiltration channel (e.g. clock/bus RF leakage, ultrasonic speaker-based
exfiltration).

This is **Week 1-2 territory** from the original plan, built as pure software
first so the detection logic can be validated before any hardware purchase:
hardware setup and real signal capture (Weeks 1-2) are simulated, and the DSP
+ anomaly pipeline (Week 2-3) is fully implemented and tested against
injected covert signals.

## How it works

```
signal source (SDR / mic, or simulate.py for now)
        |
        v
   dsp.py   -- Welch PSD -> band powers, spectral entropy,
               peak-to-average ratio, burstiness
        |
        v
 anomaly.py -- robust per-feature z-score vs. a learned baseline
               (median + MAD per feature; score = worst-feature sigma count)
        |
        v
dashboard.py -- CLI display + alert log with the likely culprit band
```

**Why robust z-scores instead of a "real" ML model?** An IsolationForest was
tried first and is a natural fit conceptually (anomaly detection, no labeled
attack data). In testing here it turned out to not reliably separate an
obviously-injected covert signal from baseline noise at realistic baseline
sizes (tens of windows), and its score isn't interpretable in absolute terms.
The median/MAD approach is simpler, needs less baseline data, and gives a
score in "sigmas" you can reason about and set a threshold against. Swapping
in a heavier multivariate model later (once weeks of real baseline data
exist) is a contained change — only `anomaly.py` would need to change.

## Run it

```bash
pip install numpy scipy scikit-learn matplotlib
python3 main.py
```

This trains a baseline on simulated quiet RF + acoustic windows, then runs a
simulated "live" stream where a covert channel switches on partway through,
printing a live-style dashboard and writing:
- `output/anomaly_timeline.png` — anomaly score over time, both channels
- `output/alert_log.json` — structured alert log

## Moving to real hardware

Only `simulate.py` needs to change. It documents the swap-in at the bottom of
the file: `RtlSdr().read_samples()` for RF, `sounddevice.rec()` for acoustic.
`main.py`, `dsp.py`, `anomaly.py`, and `dashboard.py` don't need to know or
care where the samples came from — they operate on plain numpy arrays and a
sample rate.

Suggested hardware for Week 1: an RTL-SDR dongle (~$25-35) and any USB mic
with response up to ~20kHz (most cheap USB condenser mics qualify; a proper
ultrasonic mic gets you a wider band but isn't required to start).

## Files

| File | Purpose |
|---|---|
| `simulate.py` | Stand-in signal sources; documents the hardware swap-in point |
| `dsp.py` | Raw signal -> interpretable feature vector |
| `anomaly.py` | Baseline fitting + anomaly scoring |
| `dashboard.py` | Terminal UI + alert logging |
| `main.py` | Orchestrates the full run, saves plot + alert log |

## Known limitations (honest, not hidden)

- The "covert channel" signals here are simplified OOK bursts for testing
  detectability, not models of any specific real exfiltration technique.
- Robust z-score per feature catches a strong deviation concentrated in one
  feature well; a sophisticated adversary spreading a signal thinly across
  many bands at once would need the multivariate-model upgrade mentioned
  above, plus more baseline data than 40-80 windows.
- No persistence/replay of baseline across restarts yet — each run re-learns
  baseline from scratch. Worth adding once running against real hardware for
  more than a single session.
