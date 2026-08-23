"""
dashboard.py
------------
Minimal terminal UI. No dependencies beyond stdlib so it runs anywhere.
Later this is the natural place to swap in a curses/Textual TUI or a
small web dashboard (Week 4-5 of the plan) without touching detection logic.

Score units: robust sigmas of the single worst-deviating feature (see
anomaly.py). ALERT_THRESHOLD=6 means "some feature is 6+ baseline-sigmas
from normal", which is a good, near-zero-false-positive bar for real
Gaussian-ish noise while still catching a clearly injected covert signal.
"""

BAR_WIDTH = 40
ALERT_THRESHOLD = 8.0
BAR_MAX = 15.0  # sigma value that fills the bar completely


def render_bar(score):
    frac = max(0.0, min(1.0, score / BAR_MAX))
    filled = int(frac * BAR_WIDTH)
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    tag = "ALERT" if score > ALERT_THRESHOLD else "ok   "
    return f"[{bar}] {score:6.2f}\u03c3  {tag}"


def print_header(channel_name):
    print(f"\n=== AetherHound :: {channel_name} channel ===")
    print(f"{'time':>6}  {'anomaly score (worst-feature sigma)':<58} top contributing feature")
    print("-" * 95)


def print_window(t, score, z_scores, names):
    top_idx = int(z_scores.argmax())
    print(f"{t:5.1f}s  {render_bar(score)}   {names[top_idx]}")


def log_alert(alert_log, t, channel, score, z_scores, names):
    top_idx = int(z_scores.argmax())
    entry = {
        "time_s": round(t, 2),
        "channel": channel,
        "score_sigma": round(score, 2),
        "likely_feature": names[top_idx],
    }
    alert_log.append(entry)
    return entry


def print_summary(alert_log):
    print("\n=== Alert summary ===")
    if not alert_log:
        print("No anomalies flagged.")
        return
    for e in alert_log:
        print(
            f"  t={e['time_s']:>6}s  [{e['channel']:>8}]  "
            f"score={e['score_sigma']:6.2f}\u03c3  likely: {e['likely_feature']}"
        )
