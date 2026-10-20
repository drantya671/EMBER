# Real-data run: 19 October 2026

Training completed on all 250 events in the 2018/2019 partitions. B1 and P used a uniform reservoir of 1,000,000 eligible pixel-days (seed 42); T used all 4,945 eligible event/day transitions. B1 converged in 14 iterations. The training and validation run took 1,648 seconds on the local Windows computer, excluding extraction.

Validation covered all 201 events from 2020: 322,250,010 eligible pixel-days, including 315,687 new active-fire detections. Positive prevalence was 0.000979634 (about 0.098%). The 2021 test partition was not extracted or evaluated.

Point estimates:

- B0: AP 0.000979634; Brier 0.000979634.
- B1: AP 0.0603391; Brier 0.000952994.
- P: AP 0.113578; Brier 0.00119608.
- T+B1: AP 0.0761274; Brier 0.000936314.

P ranks detections best by AP, but its Brier error is worse than the all-zero reference. T+B1 has the lowest Brier error. These results show a ranking/probability-error tradeoff; they do not establish calibration or operational usefulness. AP is **not classification accuracy**, and a small Brier score alone is not evidence of strong performance when positives are this rare. No model choice has been frozen.

AP uses 65,536 fixed log-odds bins and is explicitly approximate. Brier scores and counts are exact. The [complete validation report](validation-20261019.json) includes 95% percentile confidence intervals from 200 whole-fire bootstrap repetitions. These are per-model intervals, not paired significance tests. See the [run record](run-20261019.json) for package versions, source hashes and training diagnostics, and the [run guide](../REAL_DATA_RUN.md) for reproduction.

The app's Saved validation page displays these results from the local run folder and a preselected first-event/day example. Trained model binaries and source data remain local and are not committed. The prediction page was also exercised successfully using this real checkpoint and event fire_23654679, forecasting 2020-01-29 from observations through 2020-01-28. That is a historical demonstration, not a live wildfire forecast.
