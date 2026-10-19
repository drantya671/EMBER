"""Reproducible, resumable real training plus full 2020 validation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import importlib.metadata
from ember.pipeline import fit, save_models, load_models
from ember.streaming import raw_samples, evaluate_raw

p = argparse.ArgumentParser()
p.add_argument("--raw", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--max-pixels", type=int, default=1000000)
p.add_argument("--bootstrap", type=int, default=200)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
status = a.out / "status.json"
phase = "training"
started = time.time()

def report(**values):
    data = dict(phase=phase, elapsed_seconds=round(time.time()-started), **values)
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(status)
    print(json.dumps(data), flush=True)

try:
    config = dict(raw=str(a.raw.resolve()), max_pixels=a.max_pixels, seed=42,
                  train_years=[2018,2019], validation_year=2020, test_year_untouched=2021,
                  bootstrap=a.bootstrap, ap_method="quantized_log_odds_65536_bins",
                  packages={n:importlib.metadata.version(n) for n in ["numpy","scipy","scikit-learn","rasterio"]})
    source = Path(__file__).resolve().parents[1] / "src" / "ember"
    config["source_sha256"] = {name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                               for name in ["data.py","models.py","pipeline.py","streaming.py"]}
    config_path = a.out / "run-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Resume settings differ from original run")
    config_path.write_text(json.dumps(config, indent=2))
    if (a.out / "validation.json").exists():
        raise ValueError("Validation already completed. Use saved results.")
    if (a.out / "models.joblib").exists():
        models = load_models(a.out)
        report(stage="resumed_saved_model")
    else:
        models = fit(raw_samples(a.raw, (2018,2019), report), max_pixels=a.max_pixels, seed=42)
        models["provenance"] = {"synthetic":False, "dataset":"WildfireSpreadTS v1.0", "run":config}
        save_models(models,a.out)
    phase = "validation"
    report(stage="starting", training_fires=len(models["training_fires"]), training_pixels=models["training_pixels"])
    metrics = evaluate_raw(models,a.raw,report,a.bootstrap,a.out/"validation-example.npz")
    result = dict(synthetic=False, split="validation", scope="all 2020 events and eligible consecutive-day pixels",
                  metrics=metrics, note="AP uses fixed log-odds bins, not exact unrounded ranking. Brier scores and counts are exact. Confidence intervals resample whole fires. No 2021 evaluation performed.")
    (a.out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    phase="complete"
    report(model_folder=str(a.out.resolve()),metrics=metrics)
except Exception as exc:
    report(error=str(exc),traceback=traceback.format_exc())
    raise
