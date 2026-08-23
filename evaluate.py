"""
evaluate.py
-----------
Stress-tests the detector against every profile in attacks.py, not just the
one easy case in main.py. For each profile:

  1. Fit a fresh baseline model (same as main.py).
  2. Run PRE_ATTACK_WINDOWS of quiet data, then ATTACK_WINDOWS with the
     profile's leak active.
  3. Record: false positives during the quiet phase, whether the attack was
     ever detected, how long it took (detection latency), and the peak
     score reached during the attack.

Run: python3 evaluate.py
"""

import json
import numpy as np

import simulate
import dsp
import attacks
from anomaly import AnomalyDetector
import dashboard

WINDOW_S = 0.5
BASELINE_WINDOWS = 80
PRE_ATTACK_WINDOWS = 20
ATTACK_WINDOWS = 20

RF_BANDS = dsp.make_bands(simulate.RF_FS, n_bands=8, f_max=1_000_000)
ACOUSTIC_BANDS = dsp.make_bands(simulate.ACOUSTIC_FS, n_bands=8, f_max=24_000)


def bands_for(channel):
    return RF_BANDS if channel == "rf" else ACOUSTIC_BANDS


def fs_for(channel):
    return simulate.RF_FS if channel == "rf" else simulate.ACOUSTIC_FS


def build_baseline(channel, rng):
    fs = fs_for(channel)
    gen = simulate.generate_rf_window if channel == "rf" else simulate.generate_acoustic_window
    bands = bands_for(channel)
    feats = [
        dsp.extract_features(gen(WINDOW_S, fs=fs, covert=False, rng=rng), fs, bands)
        for _ in range(BASELINE_WINDOWS)
    ]
    return np.stack(feats)


def run_profile(profile: attacks.AttackProfile, seed: int):
    rng = np.random.default_rng(seed)
    bands = bands_for(profile.channel)

    baseline_feats = build_baseline(profile.channel, rng)
    detector = AnomalyDetector().fit(baseline_feats)

    scores = []
    alerts = []
    for i in range(PRE_ATTACK_WINDOWS + ATTACK_WINDOWS):
        active = i >= PRE_ATTACK_WINDOWS
        sig, fs = attacks.make_window(profile, WINDOW_S, active, rng)
        feats = dsp.extract_features(sig, fs, bands)
        z = detector.per_feature_z(feats)
        score = float(z.max())
        scores.append(score)
        alerts.append(score > dashboard.ALERT_THRESHOLD)

    scores = np.array(scores)
    alerts = np.array(alerts)
    pre = slice(0, PRE_ATTACK_WINDOWS)
    post = slice(PRE_ATTACK_WINDOWS, PRE_ATTACK_WINDOWS + ATTACK_WINDOWS)

    false_positives = int(alerts[pre].sum())
    detected_indices = np.where(alerts[post])[0]
    detected = len(detected_indices) > 0
    latency_s = float(detected_indices[0] * WINDOW_S) if detected else None

    return {
        "profile": profile.name,
        "channel": profile.channel,
        "description": profile.description,
        "false_positives_pre_attack": false_positives,
        "pre_attack_windows": PRE_ATTACK_WINDOWS,
        "detected": detected,
        "detection_latency_s": latency_s,
        "peak_score_during_attack": round(float(scores[post].max()), 2),
        "mean_score_pre_attack": round(float(scores[pre].mean()), 2),
        "scores": scores.tolist(),
    }


def print_table(results):
    print(f"\n{'profile':<28} {'channel':<9} {'FP(pre)':>8} {'detected':>9} {'latency':>9} {'peak score':>11}")
    print("-" * 80)
    for r in results:
        latency = f"{r['detection_latency_s']:.1f}s" if r["detection_latency_s"] is not None else "--"
        print(
            f"{r['profile']:<28} {r['channel']:<9} "
            f"{r['false_positives_pre_attack']:>7}/{r['pre_attack_windows']} "
            f"{'YES' if r['detected'] else 'no':>9} {latency:>9} {r['peak_score_during_attack']:>11.2f}"
        )


def save_plot(results, path="output/robustness_grid.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)

    t = np.arange(PRE_ATTACK_WINDOWS + ATTACK_WINDOWS) * WINDOW_S
    attack_start = PRE_ATTACK_WINDOWS * WINDOW_S

    for ax, r in zip(axes, results):
        scores = np.array(r["scores"])
        ax.plot(t, scores, color="#2b6cb0", linewidth=1.2)
        ax.axhline(dashboard.ALERT_THRESHOLD, color="crimson", linestyle="--", linewidth=0.8)
        ax.axvline(attack_start, color="gray", linestyle=":", linewidth=0.8)
        status = "DETECTED" if r["detected"] else "MISSED"
        ax.set_title(f"{r['profile']}  [{status}]", fontsize=9)
        ax.set_yscale("symlog")
        ax.tick_params(labelsize=7)

    for ax in axes[len(results):]:
        ax.axis("off")

    fig.suptitle("AetherHound robustness sweep \u2014 score timelines per attack profile", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nSaved plot: {path}")


def main():
    results = []
    for i, profile in enumerate(attacks.ALL_PROFILES):
        results.append(run_profile(profile, seed=100 + i))

    print_table(results)

    attack_results = [r for r in results if not r["profile"].endswith("benign_new_source")]
    n_detected = sum(r["detected"] for r in attack_results)
    print(f"\n{n_detected}/{len(attack_results)} attack profiles detected within {ATTACK_WINDOWS*WINDOW_S:.0f}s.")

    benign = [r for r in results if r["profile"].endswith("benign_new_source")]
    if benign:
        b = benign[0]
        note = "flagged as anomalous (expected -- it IS a deviation from baseline, just not malicious)" \
            if b["detected"] else "not flagged"
        print(f"Benign new RF source: {note}.")

    save_plot(results)
    with open("output/robustness_report.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved report: output/robustness_report.json")


if __name__ == "__main__":
    main()
