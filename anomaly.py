"""
anomaly.py
----------
Unsupervised anomaly model: learns what "normal" RF/acoustic feature vectors
look like from a baseline (covert-channel-free) capture period, then scores
new windows for how far they deviate from that learned normal.

Design note / lesson learned during testing: an IsolationForest was tried
first, since covert channels are rare/novel by nature and we have no
labeled attack data. In practice, with the small baseline sizes realistic
for a first deployment (tens of windows, not thousands), IsolationForest's
path-length scoring did not reliably separate a clearly-injected covert
signal from baseline noise, and its raw score range isn't calibrated to
anything an operator can reason about ("what does 0.15 mean?").

Instead this uses a robust per-feature deviation score:
  - baseline median + MAD (median absolute deviation, scaled to be a
    consistent estimator of std for normal-ish data) per feature
  - a window's anomaly score = the largest robust z-score across its
    features (i.e. "how many baseline-sigmas is the single worst feature")
  - median/MAD instead of mean/std because they aren't dragged around by
    the handful of outliers you WANT to detect being present in the
    baseline-fitting window itself

This is simpler, cheap to compute, works with small baseline samples, and
the resulting score is directly interpretable in sigma units, which also
makes threshold-setting meaningful instead of arbitrary. A multivariate
ML model (IsolationForest, or an autoencoder once more baseline data has
accumulated -- see Week 3 of the project plan) is a reasonable upgrade
later for catching anomalies that are spread thinly across many features
at once rather than concentrated in one, but isn't worth the calibration
risk for a first working version.
"""

import numpy as np

MAD_TO_STD = 1.4826  # scales MAD to be consistent with std under normality


class AnomalyDetector:
    def __init__(self):
        self.median_ = None
        self.robust_std_ = None
        self.fitted = False

    def fit(self, baseline_features: np.ndarray):
        """baseline_features: shape (n_windows, n_features), covert-free data."""
        self.median_ = np.median(baseline_features, axis=0)
        mad = np.median(np.abs(baseline_features - self.median_), axis=0)
        robust_std = mad * MAD_TO_STD
        # floor to avoid divide-by-near-zero on features that are ~constant
        # at baseline (a tiny absolute wobble there would otherwise register
        # as a huge sigma count)
        floor = 1e-6 * (np.abs(self.median_) + 1e-9)
        self.robust_std_ = np.maximum(robust_std, floor)
        self.fitted = True
        return self

    def per_feature_z(self, features: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("AnomalyDetector must be fit() on baseline data first")
        return np.abs(features - self.median_) / self.robust_std_

    def score(self, features: np.ndarray) -> float:
        """Higher = more anomalous. Units: robust sigmas of the worst feature."""
        return float(self.per_feature_z(features).max())

    def is_anomaly(self, features: np.ndarray, threshold: float = 6.0) -> bool:
        return self.score(features) > threshold
