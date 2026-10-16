"""Identical masks, pooled AP/Brier, and whole-fire cluster bootstrap."""
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("Need matching, nonempty labels and predictions")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected binary labels and finite probabilities in [0,1]")
    return {"ap": float(average_precision_score(y.ravel(), p.ravel())) if y.any() else None,
            "brier": float(np.mean((y - p) ** 2)), "prevalence": float(y.mean()),
            "pixels": int(y.size), "positives": int(y.sum())}


def evaluate(records, bootstrap=200, seed=42):
    """records = (fire_id, labels_on_common_mask, probabilities) per tile/day.

    Bootstrap samples are pooled pixel-weighted metrics, resampling whole fires
    with replacement; repeated IDs retain their multiplicity. No-positive AP
    replicates are omitted and their number is reported.
    """
    groups = defaultdict(list)
    for fire, y, p in records:
        if np.asarray(y).size:
            scores(y, p)
            groups[fire].append((np.asarray(y).ravel(), np.asarray(p).ravel()))
    if not groups:
        raise ValueError("No eligible evaluation pixels")
    arrays = [(np.concatenate([v[0] for v in rows]), np.concatenate([v[1] for v in rows]))
              for rows in groups.values()]
    result = scores(np.concatenate([a[0] for a in arrays]), np.concatenate([a[1] for a in arrays]))
    result["fires"] = len(arrays)
    rng = np.random.default_rng(seed)
    values = {"ap": [], "brier": []}
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    for _ in range(bootstrap if len(arrays) >= 2 else 0):
        indices = rng.integers(len(arrays), size=len(arrays))
        metric = scores(np.concatenate([arrays[i][0] for i in indices]),
                        np.concatenate([arrays[i][1] for i in indices]))
        for name in values:
            if metric[name] is not None:
                values[name].append(metric[name])
    result["bootstrap"] = {name: {"valid_replicates": len(v),
        "ci95": np.quantile(v, [.025, .975]).tolist() if v else None} for name, v in values.items()}
    return result
