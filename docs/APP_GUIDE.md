# Training and validation guide

You do not need to retrain to use EMBER: `models/real-20261019` already contains a model trained on real observations. Retraining creates a separate model; it does not improve the existing one automatically.

## What each stage does

- **Prepare** reads original 23-band daily GeoTIFFs, constructs environmental features and detection history, and forms next-day targets from consecutive dates. It saves feature tiles; it does not train a model.
- **Train** fits B1 (logistic regression), P (effective stochastic spread), and T (growth adjustment used with B1) on 2018/2019. B0 is a zero-probability reference for previously undetected pixels. The maximum training pixels controls the uniform sample used for pixel fitting, not how many validation pixels are scored.
- **Validate** compares forecasts with actual next-day detections in 2020, without fitting on that year. Average precision measures ranking (higher is better); Brier measures probability error (lower is better). Confidence intervals resample whole fire events. Different metrics can favour different models.
- **2021 is the final test** and is not used by this page. Keep it untouched while choosing models using 2020.

## Use the Train & validate page

1. Put extracted original files on the machine running the app, arranged as `data/raw/2018/<event>/YYYY-MM-DD.tif`, and similarly for 2019 and 2020. A Windows download is not available inside Codespaces until copied/uploaded there. A ZIP alone is not an extracted event folder.
2. Expand **1 · Prepare extracted GeoTIFFs**. Set **Extracted data folder** to `data/raw`. Choose a new empty prepared destination, such as `data/prepared-run1`. Click **Prepare 2018–2020** and wait for success.
3. Set **Prepared data** to that same destination. Choose a new output folder, such as `runs/my-model-01`. Keep **Maximum training pixels** at 150000 for an initial engineering run; this is a training sample, not the full training pixel population. Small samples can contain too few positives to fit reliably.
4. Click **Train models & validate**. Keep the server running. This page performs both stages and then displays scores; a full dataset can exceed Codespaces memory/disk capacity. A subset run must be labelled as a subset and must not be reported as full-year performance.
5. The output contains `models.joblib`, model metadata, and `validation.json`. Open **Saved validation** and enter the output folder to inspect its charts. GUI training does not currently save an example map; use **Predict from observations** with the new model folder to generate maps.

Never reuse a nonempty output folder. Failed validation may leave a trained checkpoint, but it does not constitute a completed evaluation.

## Recommended route for the full dataset

The GUI preparation route creates additional feature files and exact validation can use substantial RAM. The streaming command avoids that prepared copy and bounds evaluation memory:

```bash
.venv/bin/python scripts/train_real_data.py --raw data/raw --out runs/my-full-model --max-pixels 1000000 --bootstrap 200
```

This Linux/Codespaces command trains on 2018/2019 and validates 2020. On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`. It saves progress in `status.json`, the checkpoint, a validation report, and an example map. Its AP is explicitly approximate (binned); Brier is exact. See `docs/REAL_DATA_RUN.md` for resume behaviour and evaluation details.

## Generate a prediction

Choose **Predict from observations**. Leave the included model path or select your newly trained folder. Either enter an event folder on the app's machine, or upload original daily `.tif` files. Uploads take precedence over the folder. Use files from only one event, at least two days, and include all available earlier history through the issue date. Use consecutive daily observations with a consistent grid; missing history makes the eligibility mask incomplete. Do not include dates after the intended issue date: EMBER predicts the day after the last supplied file. Uploaded files are used temporarily, not added to the training set.

Confirm the trusted model and click **Generate prediction**. Select B1, P, T+B1, or B0. **Reveal low probabilities** changes only the colour range, never the probabilities; use **Fixed 0–1** for an absolute common scale. The threshold is a display filter. If all probabilities are below 0.5, a 0.5 highlight correctly shows no selected pixels. Grey cells are excluded. Prediction has no observed future layer because tomorrow's observations were not supplied as targets. Results are research estimates of new detections, not burned area or operational warnings.


## Why the map or scores can look small

The included full-year validation has 315,687 positives among 322,250,010 eligible pixel-days (about 0.098%). B0's AP is 0.0009796, not zero: all its scores tie, so AP equals the positive prevalence. B1 AP is about 0.06034, P 0.11358, and T+B1 0.07613. These exceed that baseline, but do not establish operational usefulness or good calibration. AP is a precision-recall ranking summary, not classification accuracy or precision at a selected threshold.

The fixed saved example is the first validation day, selected before scoring. It has no active sources and no observed new detections the following day. P cannot generate new ignitions and therefore returns zero across this example. Use real observations from an event/day with active detections to inspect a spread forecast; do not invent probabilities to colour an empty-source map.

The highlight slider automatically spans zero to the selected map's maximum and starts halfway up that range. Its values are actual probabilities; the nearby caption also shows percentages. Switching model or event resets the relevant range. Zero-only maps have no threshold slider, and zero-probability pixels are never highlighted. This display choice does not change the model, validation scores or probabilities.

