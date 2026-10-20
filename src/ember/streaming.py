"""Memory-bounded full-year evaluation with explicitly quantized AP."""
from collections import defaultdict
import numpy as np
from .pipeline import predict_day

BINS = 65536
LIMIT = 28.0


def probability_bins(p):
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p) | (p < 0) | (p > 1)):
        raise ValueError("Invalid probability")
    q = np.clip(p, 1e-15, 1-1e-15)
    log_odds = np.log(q) - np.log1p(-q)
    index = 1 + np.floor((np.clip(log_odds, -LIMIT, LIMIT) + LIMIT) * (BINS-3)/(2*LIMIT)).astype(np.int32)
    index[p == 0] = 0
    index[p == 1] = BINS-1
    return index


def histogram_ap(positive, total):
    """Average precision after tying scores within fixed log-odds bins."""
    positive, total = np.asarray(positive), np.asarray(total)
    tp = np.cumsum(positive[..., ::-1], axis=-1)
    counts = np.cumsum(total[..., ::-1], axis=-1)
    precision = np.divide(tp, counts, out=np.zeros_like(tp, dtype=float), where=counts > 0)
    npos = positive.sum(axis=-1)
    numerator = (precision * positive[..., ::-1]).sum(axis=-1)
    return np.divide(numerator, npos, out=np.full(np.shape(npos), np.nan), where=npos > 0)


class StreamingEvaluation:
    """Exact Brier/counts and binned AP, preserving fire clusters for bootstrap."""
    def __init__(self):
        self.records = {}

    def add(self, fire_id, y, predictions):
        y = np.asarray(y, bool)
        if not y.size:
            return
        for name, p in predictions.items():
            p = np.asarray(p, float)
            if p.shape != y.shape:
                raise ValueError("Probability/target shape mismatch")
            key = (name, fire_id)
            if key not in self.records:
                self.records[key] = [np.zeros(BINS, np.int64), np.zeros(BINS, np.int64), 0.]
            positive, total, error = self.records[key]
            bins = probability_bins(p)
            total += np.bincount(bins, minlength=BINS)
            positive += np.bincount(bins[y], minlength=BINS)
            self.records[key][2] = error + float(np.square(p-y).sum())

    def report(self, bootstrap=200, seed=42):
        if not self.records:
            raise ValueError("No evaluation data")
        result = {}
        for name in sorted({key[0] for key in self.records}):
            rows = [self.records[k] for k in sorted(self.records) if k[0] == name]
            pos = np.stack([r[0] for r in rows])
            total = np.stack([r[1] for r in rows])
            errors = np.array([r[2] for r in rows])
            pixels = total.sum(axis=1)
            positives = pos.sum(axis=1)
            ap = float(histogram_ap(pos.sum(axis=0), total.sum(axis=0)))
            metrics = dict(ap=ap if np.isfinite(ap) else None,
                           brier=float(errors.sum()/pixels.sum()),
                           prevalence=float(positives.sum()/pixels.sum()),
                           pixels=int(pixels.sum()), positives=int(positives.sum()), fires=len(rows),
                           ap_method="quantized_log_odds_65536_bins", brier_method="exact",
                           bootstrap={})
            rng = np.random.default_rng(seed)
            scores = {"ap": [], "brier": []}
            for _ in range(bootstrap if len(rows) > 1 else 0):
                weights = np.bincount(rng.integers(0, len(rows), len(rows)), minlength=len(rows))
                # Each entire fire receives its bootstrap multiplicity.
                ap_b = float(histogram_ap(weights @ pos, weights @ total))
                if np.isfinite(ap_b):
                    scores["ap"].append(ap_b)
                scores["brier"].append(float(weights @ errors / (weights @ pixels)))
            metrics["bootstrap"] = {k: {"valid_replicates": len(v),
                "ci95": np.quantile(v, [.025, .975]).tolist() if v else None} for k,v in scores.items()}
            result[name] = metrics
        return result


def raw_samples(raw, years, progress=None):
    from pathlib import Path
    from .data import read_event, samples_from_frames
    seen = set()
    for year in years:
        events = sorted(p for p in (Path(raw)/str(year)).iterdir() if p.is_dir())
        if not events:
            raise ValueError(f"No events for year {year}")
        for index, event in enumerate(events, 1):
            if event.name in seen:
                raise ValueError("Duplicate event ID across splits")
            seen.add(event.name)
            if progress:
                progress(year=year, event=index, events=len(events), fire_id=event.name)
            dates, frames, spacing = read_event(event)
            yield from samples_from_frames(event.name, year, dates, frames, spacing)


def evaluate_raw(models, raw, progress=None, bootstrap=200, snapshot=None):
    from .visuals import event_maps
    accumulator = StreamingEvaluation()
    current, tiles = None, []
    wrote_snapshot = False

    def flush():
        nonlocal wrote_snapshot
        if not tiles:
            return
        if tiles[0].fire_id in models["training_fires"]:
            raise ValueError("Validation fire overlaps training")
        y, p = predict_day(models, tiles)
        accumulator.add(tiles[0].fire_id, y, p)
        if snapshot and not wrote_snapshot:
            np.savez_compressed(snapshot, **event_maps(models, tiles), fire_id=tiles[0].fire_id,
                                issue_day=tiles[0].day, synthetic=False)
            wrote_snapshot = True

    for sample in raw_samples(raw, (2020,), progress):
        key = (sample.fire_id, sample.day)
        if key != current:
            flush()
            current, tiles = key, []
        tiles.append(sample)
    flush()
    if progress:
        progress(stage="fire_bootstrap", replicates=bootstrap)
    return accumulator.report(bootstrap=bootstrap)
