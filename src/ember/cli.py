import argparse
import hashlib
import json
from pathlib import Path

from .data import prepare, load_samples, forecast_samples
from .pipeline import fit, run_evaluation, save_models, load_models, predict_day
from .synthetic import demo_samples


def main(argv=None):
    parser = argparse.ArgumentParser(description="EMBER next-day new fire detection research")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run clearly labeled synthetic smoke experiment")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    demo.add_argument("--seed", type=int, default=42)
    prep = commands.add_parser("prepare", help="Convert extracted original WildfireSpreadTS GeoTIFFs")
    prep.add_argument("--raw", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--tile-size", type=int, default=128)
    prep.add_argument("--years", type=int, nargs="+", default=[2018, 2019, 2020])
    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--max-pixels", type=int, default=150000)
    train.add_argument("--seed", type=int, default=42)
    score = commands.add_parser("evaluate")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--model", type=Path, required=True, help="Your trusted model directory")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--bootstrap", type=int, default=200)
    score.add_argument("--test-once", action="store_true", help="Explicitly unlock the 2021 final test")
    score.add_argument("--freeze", type=Path, help="Required frozen validation decision for test")
    freeze = commands.add_parser("freeze", help="Record a model decision made using validation only")
    freeze.add_argument("--model", type=Path, required=True)
    freeze.add_argument("--choice", choices=["B0", "B1", "P", "T+B1"], required=True)
    freeze.add_argument("--reason", required=True)
    predict = commands.add_parser("predict", help="Forecast from an event history ending at the issue day")
    predict.add_argument("--event", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        print(json.dumps({"samples": prepare(args.raw, args.out, args.tile_size, tuple(args.years))}))
    elif args.command == "train":
        models = fit(load_samples(args.data, "train"), args.max_pixels, args.seed)
        print(save_models(models, args.out))
    elif args.command == "demo":
        samples = list(demo_samples(args.seed))
        models = fit((s for s in samples if s.split == "train"), seed=args.seed)
        metrics = run_evaluation(models, (s for s in samples if s.split == "validation"),
                                 bootstrap=30, seed=args.seed, predictions_dir=args.out / "predictions")
        args.out.mkdir(parents=True, exist_ok=True)
        result = {"synthetic": True, "notice": "Software smoke test only; not wildfire performance",
                  "split": "validation", "metrics": metrics}
        (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2))
    elif args.command == "freeze":
        load_models(args.model)
        validation = args.model / "validation.json"
        if not validation.exists():
            parser.error("Run validation evaluation before freezing")
        data = {"model_sha256": hashlib.sha256((args.model / "models.joblib").read_bytes()).hexdigest(),
                "validation_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
                "choice": args.choice, "reason": args.reason}
        with (args.model / "frozen.json").open("x") as f:
            json.dump(data, f, indent=2)
        print(args.model / "frozen.json")
    elif args.command == "predict":
        import numpy as np
        models = load_models(args.model)
        tiles = list(forecast_samples(args.event))
        _, predictions = predict_day(models, tiles)
        args.out.mkdir(parents=True, exist_ok=True)
        offset = 0
        for s in tiles:
            n = int(s.eligible.sum())
            maps = {}
            for name, p in predictions.items():
                grid = np.full(s.eligible.shape, np.nan)
                grid[s.eligible] = p[offset:offset+n]
                maps[name.replace("+", "_")] = grid
            np.savez_compressed(args.out / f"{s.tile}.npz", **maps, eligible=s.eligible)
            offset += n
        (args.out / "forecast.json").write_text(json.dumps({"event":tiles[0].fire_id,
            "issue_after_day":tiles[0].day, "horizon_hours":24,
            "target":"new detections since supplied record start", "tiles":len(tiles)},indent=2))
        print(args.out / "forecast.json")
    elif args.command == "evaluate":
        models = load_models(args.model)
        partition = "test" if args.test_once else "validation"
        if partition == "validation" and (args.model / "frozen.json").exists():
            parser.error("Experiment is frozen; use its existing validation results")
        if args.test_once:
            if args.freeze is None:
                parser.error("--test-once requires --freeze MODEL/frozen.json")
            frozen = json.loads(args.freeze.read_text())
            actual = hashlib.sha256((args.model / "models.joblib").read_bytes()).hexdigest()
            if frozen["model_sha256"] != actual:
                parser.error("Frozen model hash mismatch")
            validation_hash = hashlib.sha256((args.model / "validation.json").read_bytes()).hexdigest()
            if frozen["validation_sha256"] != validation_hash:
                parser.error("Validation results changed after freezing")
            # Exclusive durable marker next to model, independent of output path.
            with (args.model / "test-used.json").open("x") as f:
                json.dump({"model_sha256": actual, "out": str(args.out)}, f)
        metrics = run_evaluation(models, load_samples(args.data, partition), args.bootstrap,
                                 split=partition, predictions_dir=args.out / "predictions")
        result = {"synthetic": False, "split": partition, "metrics": metrics}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        if partition == "validation":
            (args.model / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
