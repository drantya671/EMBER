# Real trained EMBER checkpoint

This is the unchanged model trained on the original WildfireSpreadTS 2018/2019 partitions: 250 events, a uniform sample of 1,000,000 eligible pixel-days, and 4,945 whole-event growth transitions. It is not trained on synthetic data. The 2020 validation report and first event/day probability map are included so a fresh clone can display measured results without downloading the full dataset.

`models.joblib` SHA256: `08c482d36030c48e5e7217c50f5eb76b42254290dc8ca9a03894eee62b446b86`.

Use Python 3.12 and `python -m pip install -r requirements-real.txt` from the repository root to reproduce the training package versions. Only load this checkpoint from a trusted copy of EMBER: joblib is a pickle format. New predictions require original event observations under `data/raw` or another supplied path.

The checkpoint's embedded training provenance retains the historical machine path; it is descriptive and is never used to locate current data. The portable run record here omits that path. The original local run remains preserved under `runs/real-20261019`.

WildfireSpreadTS v1.0: Sebastian Gerard, Yu Zhao, Josephine Sullivan (2023), https://doi.org/10.5281/zenodo.8006177, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Included maps are derived model outputs and observation masks, not a redistribution of the entire dataset. Full results and limitations: `docs/results/README.md`. 2021 remains unevaluated.
