# EMBER
Environmental Model for Burn Evaluation and Risk

A runnable research pipeline for **new active-fire detections on the next day**, using WildfireSpreadTS. This is not a validated operational fire forecast or a burned-area estimator.

Implemented: B0 persistence under the new-detection mask, B1 logistic regression, P stochastic constant-drift front, and T pooled growth forecasting combined with B1. W and N remain optional extensions; the proposal requires at least two mathematical modules and this implementation selects P and T.

## Start in VS Code / Codespaces

For the interim review, open the [Canva presentation](https://canva.link/j375grb9arwzgaa) and the [presenter's demo guide](docs/INTERIM_DEMO.md). The app includes a January 2020 case with saved predictions and next-day detections. You can demonstrate the threshold controls without downloading raw data.

### Visual application

**Windows quick start (Python 3.12 installed):** clone this repository using VS Code's **Git: Clone**, open the EMBER folder, then choose **Terminal → Run Task → EMBER: set up and launch**. The task creates `.venv`, installs the matching dependencies once, and opens the app at http://localhost:8501. Keep its terminal running. No retraining or full dataset download is required to explore the included real results.

You can also run `py -3.12 scripts/start_app.py` in the VS Code terminal. Later launches reuse the environment. For F5, select `.venv` with **Python: Select Interpreter**, then choose **EMBER visual application**.

Manual setup after creating your environment:

```bash
python -m pip install -r requirements-real.txt
python -m streamlit run app.py
```

Open http://localhost:8501 on the same machine. In Codespaces, open port **8501** from the Ports panel and keep its visibility **Private**. You can also select **EMBER visual application** in VS Code's Run and Debug menu and press F5.

The application opens on **real 2020 validation results** and includes the actual trained model under `models/real-20261019`. It offers side-by-side probability maps, model comparison charts, downloads, real-data preparation/training/validation, and predictions using that model and an event folder. No synthetic demonstration is shown in the application. Paths in the interface refer to the machine running it. The interface is a single-user research tool; do not expose it as an unauthenticated public service.

Viewing the included results requires no dataset download. Real training requires the original dataset; inference with the included trained model needs only the relevant event observations. Maps show pixel coordinates, not geographic basemap overlays. Use Python 3.12 with `requirements-real.txt` for checkpoint compatibility.

**Why `.venv` does not appear in Git:** it contains installed packages and machine-specific paths. Recreate it from the dependency files. The published checkpoint is tracked under `models/`; working input data and generated runs remain excluded from ordinary Git commits. Large dataset downloads belong in GitHub Releases rather than Git history.

### Command-line workflow

From the EMBER folder, using Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,geo]'
python -m pytest -q
python -m ember demo --out runs/demo
```

With uv installed, `uv sync --extra dev --extra geo` and `uv run ember demo` are also supported. On Windows activate with `.venv\Scripts\Activate.ps1` and select that interpreter in VS Code; the checked-in interpreter setting targets the local `.venv` folder on either platform.

The demo generates synthetic fire sequences, trains on synthetic 2018/2019 events, and evaluates synthetic 2020 events. It writes `metrics.json` and per-tile probability maps in `runs/demo/predictions/`. These scores test software behavior and are **not evidence of real wildfire skill**. The separately named **EMBER synthetic demo** launch configuration is only a software test; the default launch opens the real-data application.

## Real data workflow

See [GitHub dataset and checkpoint instructions](docs/GITHUB_DATA.md) for the release mirror, part verification and portable setup. The complete real trained checkpoint is included in this repository; the application opens its real results by default.

Download and extract the original [WildfireSpreadTS archive](https://zenodo.org/records/8006177) separately. It is about 48.4 GB compressed; allow substantial additional disk space. No automatic large download is triggered. Dataset licensing is separate from this repository's MIT license; retain the dataset attribution and CC BY 4.0 notice.

Expected input:

```text
data/raw/2018/<event-id>/2018-07-01.tif
data/raw/2018/<event-id>/2018-07-02.tif
data/raw/2019/<event-id>/...
data/raw/2020/<event-id>/...
data/raw/2021/<event-id>/...
```

```bash
ember prepare --raw data/raw --out data/prepared --years 2018 2019 2020
ember train --data data/prepared --out runs/model --max-pixels 150000
ember evaluate --data data/prepared --model runs/model --out runs/validation --bootstrap 200
```

The reader accepts the **original 23-band GeoTIFFs**, not normalized tensors or the upstream HDF5 conversion. It checks dates, grid consistency, band count and original HHMM/NaN fire encoding. The band order must be the documented original order; see `ember.data.BANDS`. NaN in that fire band means no detection, not an explicit clear-sky observation. Midnight detections are preserved. Other input NaNs are imputed using training-only statistics. Forecast bands are omitted until their issue/valid times are audited.

Tiles are non-overlapping, fixed at 128 pixels except smaller edge tiles; no pixel is dropped or duplicated. Distances and directions are computed over the entire event frame before tiling. Negative days are retained. Only consecutive days form 24-hour targets. History includes earlier detections from the same event. A missing history day cannot establish that a location never burned.

Training uses a bounded, uniform pixel reservoir, not class-balanced sampling. Increase `--max-pixels` after checking memory and positive counts. Preparation streams frames. Exact evaluation and whole-fire bootstrap currently hold eligible labels/predictions in memory; full-year evaluation can need several GB and substantial time. Start with a clearly labeled subset for engineering checks, then evaluate the complete validation year with sufficient RAM. Do not present subset scores as full-dataset scores.

## Final test protocol

For the complete downloaded archive on a memory-limited computer, use the [real-data run guide](docs/REAL_DATA_RUN.md). It streams raw observations, saves a resumable model checkpoint, and evaluates the complete 2020 year with exact Brier scores and explicitly approximate, binned AP. Open **Saved validation** in the app to inspect the saved results and maps.

Inspect 2020 results and choose the model **before** unlocking 2021:

```bash
ember freeze --model runs/model --choice B1 --reason 'Selected using 2020 AP and Brier'
ember prepare --raw data/raw --out data/test --years 2021
ember evaluate --data data/test --model runs/model --out runs/final-test --test-once --freeze runs/model/frozen.json
```

`--choice B1` is an example, not a claim that B1 wins. The freeze records the model and validation hashes, choice and reason. The final test creates an exclusive `test-used.json` marker next to the model, even if evaluation later fails. Investigate failures without tuning to test results; deliberately restarting a failed final test requires a documented manual decision. Keep the final test results for all predeclared models, with the frozen choice as the primary result. Software guards do not replace experimental discipline.

Only load your own trusted `models.joblib` files: joblib uses Python pickle. Keep training/evaluation package versions the same.

To produce maps without tomorrow's labels, supply an event folder containing only observations through the chosen issue day:

```bash
ember predict --event data/current-event --model runs/model --out runs/forecast
```

The folder needs at least two original-format daily GeoTIFFs. The command uses the last supplied day as the issue day and all supplied history for the candidate mask. It writes probability arrays, the eligibility mask and issue-day metadata; excluded pixels are NaN. These are model outputs, not validated operational forecasts.

## What was corrected

- Active detections are noisy proxies. “Not detected previously in the available event record” does not establish “never burned.”
- The target and candidate mask use **all available prior detections**, not only yesterday. B0 is consequently all-zero and its AP equals prevalence when positives exist.
- P uses a stable first-passage expression and handles zero noise, equality at the boundary and absent sources. The supplied P is an isotropic effective-rate model, not a Rothermel implementation.
- T uses `log1p`, pooled fitting, residual smearing and feasible count bounds. It allocates one whole-event forecast across all tiles through a probability-preserving odds shift; top-k is not used for probability scoring.
- The original data sources are MODIS cover, SRTM terrain, GRIDMET weather and GFS forecasts, not bundled LANDFIRE/ERA5-Land. Land-cover classes are categorical, and wind/aspect use both sine and cosine.
- AP is the explicitly chosen PR summary; no-positive cases return null. Brier and whole-fire bootstrap use the same mask for every model. Probabilities are not assumed calibrated merely because they lie in [0,1].

See [the corrected project text](docs/PROJECT_IDEA_CORRECTED.md) and [technical decisions](docs/TECHNICAL_NOTES.md). The original Word file is not overwritten. Existing repository license and Drive link are retained.

## Sources

- Gerard, Zhao and Sullivan (2023), [WildfireSpreadTS paper](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf).
- [Dataset release and documentation](https://zenodo.org/records/8006177).
- [Upstream loader and raw-band mapping](https://github.com/SebastianGer/WildfireSpreadTS/blob/main/src/dataloader/FireSpreadDataset.py). EMBER uses its own reader and does not reuse the upstream sine-only angular encoding.

