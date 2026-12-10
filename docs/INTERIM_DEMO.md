# EMBER interim review

[Open the Canva deck](https://canva.link/j375grb9arwzgaa). Allow about seven minutes, with two minutes in the application. Open both before presenting.

## Before the meeting

In the terminal of the EMBER **Codespace** in desktop VS Code, run the following from the repository root. Once the milestone is merged, you can instead use an updated main branch. Save any local work before switching branches.

```bash
git fetch origin
git switch milestone/interim-demo
python3.12 scripts/start_app.py
```

In **Ports**, open the forwarded address for **8501** and keep visibility **Private**. If the launcher says the port is occupied, open that address to see whether EMBER is already running. A different service on 8501 can stay running while you launch EMBER with `.venv/bin/python -m streamlit run app.py --server.port 8502`. Open the corresponding forwarded address. The walkthrough below works with the bundled model results. It requires no retraining or raw GeoTIFF upload.

## Slides to live demo

| Meeting segment | Evidence and speaker cue |
|---|---|
| Objective · 45 s | Given one known wildfire event and observations through today, estimate which previously undetected pixels will have their first recorded satellite detection tomorrow. The intended final output is a reproducible forecast map and a held-out evaluation. A blank pixel in the forecast can indicate exclusion by the detection history. |
| Completed work · 60 s | Explain how daily 23-band GeoTIFFs produce a history mask and consecutive-day training labels. The saved checkpoint used 250 training fires from 2018–19 and a uniform one-million-pixel-day sample for pixel fitting. T learned from 4,945 event-day transitions. |
| Models and results · 75 s | B0 predicts zero on eligible pixels. B1 uses a logistic regression. P uses the probability of reaching a pixel from its nearest active source within 24 hours. T estimates tomorrow’s event total from today’s new count and mean ERC. T+B1 shifts B1’s log odds until the probabilities add up to T’s total. |
| Live program · 2 min | Follow the case below. Introduce it as a replay using the existing checkpoint. The new milestone contribution is the reproducible active case and its interactive error analysis. |
| Unresolved issues · 45 s | The labels record satellite detections and can miss physical fire. P cannot initiate spread without a current source. Count matching does not establish probability calibration. A single selected case cannot establish generalization. |
| Remaining work and priorities · 60 s | First audit observation timing and missing history. Next use 2020 to examine reliability, false alarms, no-source cases and event count errors. Then agree on the primary metric, freeze the model and any operating threshold, and evaluate 2021 once. Deliver the frozen configuration, held-out report with uncertainty, and reproducible application. |

## Two-minute live demonstration

1. In **Saved validation**, leave the default run at `models/real-20261019`. Point out that the charts cover **201 events in 2020**. P achieved the highest approximate average precision (0.11358). T+B1 had the lowest Brier error (0.0009363). AP measures ranking. Brier measures squared probability error. These are point estimates with whole-event bootstrap uncertainty.
2. Select **Active spread case** and **P**. For event `fire_23654679`, the forecast uses history through January 7. Select **Active on issue day** to see four detected source pixels. Select **Observed next day** to see the 33 new detections on January 8. The eligible area contains 98,444 pixels.
3. Select **Hits and misses**. At the initial P threshold of about 35.43%, there are **12 hits, 16 false alarms and 21 misses**. Of 28 flagged pixels, 12 were correct (42.9% precision). Of 33 observed positives, 12 were found (36.4% recall).
4. Lower the threshold toward **20%**. At 20%, the result is **16 hits, 32 false alarms and 17 misses**. Four more observed pixels are found at the cost of 16 additional false alarms. P’s expected total remains 28.17. Neither the underlying probabilities nor the year-wide charts change. The two thresholds illustrate a trade-off and have no operational cut-off status.
5. Return to the slides for limitations and the work plan. If time allows, switch to **T+B1** and compare its expected count of 18.49 with B1’s 6.91. Neither model recovered the observed count of 33 on this date.

If the port or network fails during the meeting, use steps 2–4 as the worked case and identify it as a replay of saved outputs. The [case record](../models/real-20261019/validation-active-example.json) gives the underlying numbers. Avoid presenting a static replay as a live inference.

## Evidence and reproducibility

![Three views of the January 8 case showing the P forecast, observed new detections, and errors at a 20 percent threshold.](figures/interim-case.png)

The [full-year report](../models/real-20261019/validation.json) uses 322,250,010 eligible pixel-days, including 315,687 positives. Its AP uses 65,536 score bins and its Brier scores are exact. The new case is the first 2020 event and consecutive date pair in sorted order with at least one active source and one new next-day detection. Selection uses the observed outcome to find an informative example. It does not use a model score. Tomorrow’s label is used for retrospective comparison only.

To regenerate the case from extracted [WildfireSpreadTS](https://doi.org/10.5281/zenodo.8006177) data in the project environment, run `.venv/bin/python scripts/build_interim_case.py --raw data/raw --out runs/rebuilt-interim`. The output JSON identifies each source file, its SHA-256, the selection rule and the checkpoint hash. The derived maps use data by Gerard, Zhao and Sullivan (2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The existing checkpoint and full-year scores are unchanged. This milestone does not report a 2021 test result.
