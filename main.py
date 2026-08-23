"""
main.py
-------
End-to-end demo run of the AetherHound pipeline, entirely in simulation:

  1. Capture a "baseline" period per channel (RF, acoustic) with no covert
     activity -> extract features -> fit an AnomalyDetector on each.
  2. Run a simulated "live" stream where a covert channel switches on
     partway through.
  3. For each window: extract features -> score -> print to the dashboard ->
     log an alert if the score crosses threshold.
  4. Save a PNG plot of the anomaly score timeline for both channels, and a
     JSON alert log.

Run: python3 main.py
"""

import json
import numpy as np

import simulate
import dsp
import dashboard
from anomaly import AnomalyDetector

WINDOW_S = 0.5          # seconds of signal per analysis window
BASELINE_WINDOWS = 80   # windows used to learn "normal"
LIVE_WINDOWS = 40        # windows in the simulated live run
COVERT_STARTS_AT = 20    # window index where covert channel switches on

RF_BANDS = dsp.make_bands(simulate.RF_FS, n_bands=8, f_max=1_000_000)
ACOUSTIC_BANDS = dsp.make_bands(simulate.ACOUSTIC_FS, n_bands=8, f_max=24_000)


def build_baseline(gen_fn, fs, bands, n_windows, rng):
    feats = []
    for _ in range(n_windows):
        sig = gen_fn(WINDOW_S, fs=fs, covert=False, rng=rng)
        feats.append(dsp.extract_features(sig, fs, bands))
    return np.stack(feats)


def run_channel(name, gen_fn, fs, bands, rng):
    print(f"\nTraining baseline model for {name} channel "
          f"({BASELINE_WINDOWS} windows, {BASELINE_WINDOWS*WINDOW_S:.0f}s of quiet capture)...")
    baseline_feats = build_baseline(gen_fn, fs, bands, BASELINE_WINDOWS, rng)
    detector = AnomalyDetector().fit(baseline_feats)
    names = dsp.feature_names(bands)

    dashboard.print_header(name)
    alert_log = []
    scores = []
    for i in range(LIVE_WINDOWS):
        covert = i >= COVERT_STARTS_AT
        sig = gen_fn(WINDOW_S, fs=fs, covert=covert, rng=rng)
        feats = dsp.extract_features(sig, fs, bands)
        z = detector.per_feature_z(feats)
        score = float(z.max())
        scores.append(score)
        t = i * WINDOW_S
        dashboard.print_window(t, score, z, names)
        if score > dashboard.ALERT_THRESHOLD:
            dashboard.log_alert(alert_log, t, name, score, z, names)

    dashboard.print_summary(alert_log)
    return scores, alert_log


def save_plot(rf_scores, acoustic_scores, path="output/anomaly_timeline.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(LIVE_WINDOWS) * WINDOW_S
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    for ax, scores, name in zip(axes, [rf_scores, acoustic_scores], ["RF", "Acoustic"]):
        ax.plot(t, scores, color="#2b6cb0", linewidth=1.5)
        ax.axhline(dashboard.ALERT_THRESHOLD, color="crimson", linestyle="--",
                   linewidth=1, label="alert threshold")
        ax.axvline(COVERT_STARTS_AT * WINDOW_S, color="gray", linestyle=":",
                   linewidth=1, label="covert channel starts")
        ax.set_ylabel("anomaly score (\u03c3)")
        ax.set_title(f"{name} channel")
        ax.legend(loc="upper left", fontsize=8)

    axes[-1].set_xlabel("time (s)")
    fig.suptitle("AetherHound — simulated anomaly score timeline")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nSaved plot: {path}")


def main():
    rng = np.random.default_rng(42)

    rf_scores, rf_alerts = run_channel(
        "RF", simulate.generate_rf_window, simulate.RF_FS, RF_BANDS, rng
    )
    acoustic_scores, acoustic_alerts = run_channel(
        "acoustic", simulate.generate_acoustic_window, simulate.ACOUSTIC_FS, ACOUSTIC_BANDS, rng
    )

    save_plot(rf_scores, acoustic_scores)

    with open("output/alert_log.json", "w") as f:
        json.dump(rf_alerts + acoustic_alerts, f, indent=2)
    print("Saved alert log: output/alert_log.json")


if __name__ == "__main__":
    main()
