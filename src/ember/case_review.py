"""Threshold diagnostics for one retrospective event/day on its eligible grid."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThresholdReview:
    # Codes: 0 correct negative, 1 false alarm, 2 missed, 3 hit; NaN = excluded.
    outcomes: np.ndarray
    counts: tuple[int, int, int, int]

    @property
    def precision(self):
        _, false_alarm, _, hit = self.counts
        return hit / (hit + false_alarm) if hit + false_alarm else None

    @property
    def recall(self):
        _, _, missed, hit = self.counts
        return hit / (hit + missed) if hit + missed else None


def threshold_review(probabilities, observed, threshold):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(observed, dtype=float)
    if p.ndim != 2 or p.shape != y.shape:
        raise ValueError("Probability and observed maps must share a two-dimensional grid")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    if np.isinf(p).any() or np.isinf(y).any():
        raise ValueError("Use NaN to mark excluded pixels")
    eligible = np.isfinite(p)
    if not np.array_equal(eligible, np.isfinite(y)):
        raise ValueError("Forecast and observed maps must use the same eligibility mask")
    p, y = p[eligible], y[eligible]
    if ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected probabilities in [0, 1] and binary observations")
    # Match the app's display convention: zero never counts as a flagged pixel.
    flagged = (p > 0) & (p >= threshold)
    codes = flagged.astype(np.uint8) + 2 * y.astype(np.uint8)
    outcomes = np.full(eligible.shape, np.nan)
    outcomes[eligible] = codes
    tn, fp, fn, tp = np.bincount(codes, minlength=4)
    return ThresholdReview(outcomes, (int(tn), int(fp), int(fn), int(tp)))
