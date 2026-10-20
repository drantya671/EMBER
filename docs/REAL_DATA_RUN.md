# Full real-data training and validation

The original WildfireSpreadTS v1.0 ZIP has MD5 `dc1a04e63ccc70037b277d585b8fe761`.
The extraction script verifies it and extracts only 2018–2020, leaving 2021 in the archive.

```bash
python scripts/extract_real_data.py --archive /path/to/WildfireSpreadTS.zip --out /path/to/data
python scripts/train_real_data.py --raw /path/to/data/raw --out runs/real-model --max-pixels 1000000 --bootstrap 200
```

Run these from the repository with its environment installed. The training script streams raw event frames, avoiding a second full copy of prepared feature arrays. It visits all 2018/2019 events, keeps a uniform reservoir of up to one million eligible pixels (seed 42), and fits T on every training event/day transition. No positive oversampling is used. December 2017 context attached to an original 2018 event contributes history only, with no pre-2018 issue dates emitted. Events extending into a later split year still fail explicitly.

Validation visits all 2020 events and consecutive-day targets. The full-scale evaluator reports exact pixel counts and Brier scores. **AP is approximate:** it computes average precision after tying probabilities within 65,536 fixed log-odds bins (range -28 to 28, with dedicated zero/one bins). It is not the exact unrounded AP from the small-data CLI evaluator. This monotone binning bounds memory while preserving fine resolution at low probabilities. Confidence intervals resample whole fires with multiplicity, using 200 repetitions and seed 42. AP intervals inherit the binning approximation. These methodological details must accompany any published scores.

The output directory contains trusted model artifacts, source hashes and package versions in `run-config.json`, live `status.json`, and completed `validation.json`. A fixed example from the first validation event/day appears in `validation-example.npz`; it is not selected for high performance. In the visual app, use **Saved validation** to inspect the report and example map. Use **Predict from observations** with the trained model folder for inference.

Re-running the same command resumes from a successfully saved model if validation was interrupted. A completed validation report is never overwritten. If training failed before saving a model, the training pass restarts. Status files explain errors rather than silently excluding events. The run does not freeze a winner or evaluate 2021 automatically.

An optional ignored `.ember-local.json` can set `model_folder`, `raw_folder`, and `event_folder` for the app on a specific machine. Data and model binaries remain outside Git.
