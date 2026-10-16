"""Streaming feature training, event-level T fitting, and shared evaluation."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import platform

import joblib
import numpy as np

from .data import FEATURE_NAMES
from .models import LogisticBaseline, StochasticFront, GrowthModel, match_expected_count
from .evaluation import evaluate


def training_arrays(samples, max_pixels=150000, seed=42):
    """Uniform priority reservoir: no per-tile or positive-class oversampling."""
    if max_pixels < 100:
        raise ValueError("max_pixels must be at least 100")
    rng = np.random.default_rng(seed)
    xs, ys, ds, keys = [], [], [], []
    events = {}
    ids = set()
    for s in samples:
        if s.split != "train":
            raise ValueError("Training accepts 2018/2019 only")
        ids.add(s.fire_id)
        key = (s.fire_id, s.day)
        row = events.setdefault(key, [s.growth_today, s.growth_next, 0., 0])
        if row[:2] != [s.growth_today, s.growth_next]:
            raise ValueError("Inconsistent whole-event counts across tiles")
        erc = s.x[..., FEATURE_NAMES.index("ERC")]
        finite = np.isfinite(erc)
        row[2] += float(erc[finite].sum())
        row[3] += int(finite.sum())
        mask = s.eligible
        if not mask.any():
            continue
        xs.append(s.x[mask]); ys.append(s.y[mask]); ds.append(s.distance[mask])
        keys.append(rng.random(int(mask.sum())))
        if sum(len(k) for k in keys) > max_pixels * 2:
            x, y, d, k = map(np.concatenate, (xs, ys, ds, keys))
            keep = np.argpartition(k, max_pixels - 1)[:max_pixels]
            xs, ys, ds, keys = [x[keep]], [y[keep]], [d[keep]], [k[keep]]
    if not xs:
        raise ValueError("No training pixels")
    x, y, d, k = map(np.concatenate, (xs, ys, ds, keys))
    if len(k) > max_pixels:
        keep = np.argpartition(k, max_pixels - 1)[:max_pixels]
        x, y, d = x[keep], y[keep], d[keep]
    rows = list(events.values())
    return x, y, d, rows, sorted(ids)


def fit(samples, max_pixels=150000, seed=42):
    x, y, d, rows, ids = training_arrays(samples, max_pixels, seed)
    b1 = LogisticBaseline().fit(x, y)
    p = StochasticFront().fit(d, y)
    t = GrowthModel().fit([r[0] for r in rows], [r[2]/r[3] if r[3] else np.nan for r in rows],
                          [r[1] for r in rows])
    return {"B1": b1, "P": p, "T": t, "schema": 1, "features": FEATURE_NAMES,
            "training_fires": ids, "training_pixels": len(y), "seed": seed,
            "python": platform.python_version()}


def predict_day(models, tiles):
    """Allocate T's count once across the full event/day, never once per tile."""
    if len({(s.fire_id, s.day) for s in tiles}) != 1:
        raise ValueError("predict_day requires one event/day")
    if len({s.tile for s in tiles}) != len(tiles):
        raise ValueError("Duplicate tile")
    base, targets, distance, ercs = [], [], [], []
    for s in tiles:
        mask = s.eligible
        base.append(models["B1"].predict(s.x[mask]) if mask.any() else np.array([]))
        targets.append(s.y[mask])
        distance.append(s.distance[mask])
        ercs.append(s.x[..., FEATURE_NAMES.index("ERC")].ravel())
    b1 = np.concatenate(base)
    y = np.concatenate(targets)
    if not y.size:
        return y, {name: np.array([]) for name in ("B0", "B1", "P", "T+B1")}
    erc = np.concatenate(ercs)
    dryness = float(np.mean(erc[np.isfinite(erc)])) if np.isfinite(erc).any() else np.nan
    count = models["T"].predict([tiles[0].growth_today], [dryness], [len(y)])[0]
    return y, {"B0": np.zeros_like(b1), "B1": b1,
               "P": models["P"].predict(np.concatenate(distance)),
               "T+B1": match_expected_count(b1, count)}


def run_evaluation(models, samples, bootstrap=200, seed=42, split="validation", predictions_dir=None):
    if models["schema"] != 1 or tuple(models["features"]) != FEATURE_NAMES:
        raise ValueError("Model schema mismatch")
    records = defaultdict(list)
    current, tiles, closed = None, [], set()

    def flush():
        if not tiles:
            return
        y, predictions = predict_day(models, tiles)
        for name, pred in predictions.items():
            records[name].append((tiles[0].fire_id, y, pred))
        if predictions_dir:
            root = Path(predictions_dir)
            root.mkdir(parents=True, exist_ok=True)
            offset = 0
            for sample in tiles:
                n = int(sample.eligible.sum())
                maps = {}
                for name, pred in predictions.items():
                    grid = np.full(sample.y.shape, np.nan)
                    grid[sample.eligible] = pred[offset:offset+n]
                    maps[name.replace("+", "_")] = grid
                token = hashlib.sha256(f"{sample.fire_id}/{sample.day}/{sample.tile}".encode()).hexdigest()[:24]
                np.savez_compressed(root / f"{token}.npz", **maps, target=sample.y,
                                    eligible=sample.eligible, fire_id=sample.fire_id,
                                    day=sample.day, tile=sample.tile)
                offset += n

    for s in samples:
        if s.split != split or s.fire_id in models["training_fires"]:
            raise ValueError("Evaluation split or fire identity overlaps training")
        key = (s.fire_id, s.day)
        if key != current:
            flush()
            if current is not None:
                closed.add(current)
            if key in closed:
                raise ValueError("Samples must be contiguous by event/day")
            current, tiles = key, []
        tiles.append(s)
    flush()
    if not records:
        raise ValueError("No evaluation data")
    return {name: evaluate(rows, bootstrap, seed) for name, rows in records.items()}


def save_models(models, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "models.joblib"
    if path.exists():
        raise ValueError("Use a fresh model directory; do not overwrite frozen experiments")
    joblib.dump(models, path)
    metadata = {k: models[k] for k in ("schema", "features", "training_fires", "training_pixels", "seed", "python")}
    metadata["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return path


def load_models(folder):
    """Only load model artifacts you created/trust: joblib uses Python pickle."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    path = folder / "models.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Model hash differs from recorded metadata")
    return joblib.load(path)
