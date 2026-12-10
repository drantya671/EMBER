"""Reproduce the bundled 2020 active-fire teaching case using a trusted checkpoint."""
import argparse
from datetime import date, timedelta
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from ember.data import read_event, samples_from_frames
from ember.evaluation import scores
from ember.pipeline import load_models
from ember.visuals import event_maps


def build(raw, model, out, *, reader=read_event):
    models = load_models(model)
    year_dir = raw / "2020"
    if not year_dir.is_dir():
        raise ValueError(f"Missing extracted 2020 event directory: {year_dir}")
    for event in sorted(p for p in year_dir.iterdir() if p.is_dir()):
        if event.name in models["training_fires"]:
            raise ValueError("Validation event overlaps the checkpoint's training fires")
        dates, frames, spacing = reader(event)
        stream = samples_from_frames(event.name, 2020, dates, frames, spacing)
        for day, rows in groupby(stream, key=lambda tile: tile.day):
            tiles = list(rows)
            if not any(t.today.any() for t in tiles) or not any(t.y.any() for t in tiles):
                continue
            maps = event_maps(models, tiles)
            tomorrow = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
            eligible = np.isfinite(maps["Observed next day"])
            y = maps["Observed next day"][eligible]
            summary = {
                "dataset": "WildfireSpreadTS (Gerard, Zhao & Sullivan, 2023)",
                "dataset_doi": "10.5281/zenodo.8006177", "dataset_license": "CC BY 4.0",
                "split": "validation", "year": 2020, "synthetic": False,
                "selection": "First 2020 event and consecutive issue/target dates in sorted order with at least one current active pixel and at least one new next-day detection. Selection uses observed labels for illustration, never model scores.",
                "scope": "One retrospectively selected example; not an estimate of overall performance.",
                "fire_id": event.name, "issue_day": day, "target_day": tomorrow,
                "history_dates": [d for d in dates if d <= day],
                "model_sha256": sha256((model / "models.joblib").read_bytes()).hexdigest(),
                "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(event.glob("*.tif")) if p.name[:10] <= tomorrow},
                "shape": list(eligible.shape), "eligible_pixels": int(y.size),
                "active_today": int(np.nansum(maps["Active on issue day"])),
                "observed_new": int(y.sum()), "models": {},
            }
            for name in ("B0", "B1", "P", "T+B1"):
                p = maps[name][eligible]
                metric = scores(y, p)
                summary["models"][name] = {
                    "expected_count": float(p.sum()), "max_probability": float(p.max()),
                    "ap_exact": metric["ap"], "brier": metric["brier"],
                }
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "validation-active-example.npz", **maps,
                                fire_id=event.name, issue_day=day, synthetic=False)
            (out / "validation-active-example.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            return summary
    raise ValueError("No validation event/day satisfied the selection rule")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Parent of the 2020 directory")
    parser.add_argument("--model", type=Path, default=Path("models/real-20261019"))
    parser.add_argument("--out", type=Path, required=True, help="Directory for regenerated map and JSON")
    args = parser.parse_args()
    result = build(args.raw, args.model, args.out)
    print(result["fire_id"], result["issue_day"], result["target_day"], result["observed_new"])
