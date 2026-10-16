# Technical decisions

## Target and evidence

For an event, define `H_t = OR(A_s, s <= t)` from its available detection record. Candidates are `~H_t`; the target is `A_(t+1) AND ~H_t`. An explicit observation-validity mask, when available, must also restrict scoring. The original dataset's nondetection NaNs are not that mask. Previously undetected fire, reappearance after occlusion and physical spread cannot be separated reliably here. The first record is left-censored; no earlier history is invented.

Prediction is issued after the input day's observations, for the next daily observation window. No target-day observations enter features. This is a retrospective benchmark: product latency, compositing windows, annual cover availability, and event extents selected after the event prevent claims of real-time deployability without a separate issue-time audit. Neighboring event boxes can overlap; examine geographic/time duplicates before interpreting event-bootstrap intervals as fully independent. Cross-year identities must be resolved rather than randomly split.

## Baselines and scoring

Copy-today B0 becomes zero everywhere on the new-detection candidate set. It is a useful null reference, not a competitive spread model. Constant predictions have AP equal to prevalence when positives exist. AP is undefined for a no-positive evaluation and is reported as null; Brier remains defined. Do not drop no-positive days. Scores are pooled and pixel-weighted, with 95% percentile intervals obtained by resampling complete fires. Replicates without positives are excluded from AP intervals and counted explicitly. A single-fire evaluation cannot support a fire-bootstrap interval.

Class weighting changes the fitted class prior and can damage probability calibration. B1 instead uses unweighted loss and uniform training-pixel sampling. Any later class-balanced variant needs validation calibration or a justified prior correction, with calibration data separated from model-selection assessment. P and T+B1 are probability-valued research heuristics; evaluate their Brier scores rather than assuming calibration.

## Module P

The Brownian expression in the proposal is mathematically correct for a one-dimensional constant drift and constant diffusion. `dX` is a stochastic increment, not a derivative. Its event is first arrival by the horizon, not activity exactly at the horizon. For sigma zero, use `R*t >= d`, including equality. If no active source exists, return zero rather than the distance transform's artificial boundary source.

For `R >= 0`, set `a=(R*t-d)/(sigma*sqrt(t))` and `b=(d+R*t)/(sigma*sqrt(2*t))`. The second first-passage term is exactly `0.5*exp(-a*a/2)*erfcx(b)`. This avoids the overflow-underflow product in the original implementation suggestion. Tests compare the result to the direct formula in its safe region and to the reflection principle at zero drift.

The initial P fits one effective speed and diffusion by bounded Bernoulli composite likelihood on training pixels. This deliberately implements the pooled isotropic version; fuel-dependent speeds, barriers, spotting, varying drift and validated moisture inputs are not implemented. Pixel dependence invalidates naive independent-pixel parameter standard errors. Coefficients inferred from noisy daily detections must not be advertised as physical spread rates. Global Fire Atlas comparison would need matched definitions and an independent holdout, not just plausible magnitudes.

In an extension, `exp(-c*moisture)` decreases speed with moisture; a variable called dryness must not be substituted without reversing the effect. ERA5/GRIDMET humidity and ERC are not direct fuel-moisture measurements. Use actual moisture or name the proxy explicitly. A simplified multiplicative speed formula is an empirical heuristic, not the full Rothermel model. Metres/hour, m/s and hour-based diffusion must be converted consistently. Never treat degrees of latitude as metres. Geographic grids in the reader use a local spherical distance approximation at the event midpoint; projected metre grids are preferable for precise rate interpretation.

## Module T

Use `z_t=log(1+y_t)` to support zero detections, and fit `z_(t+1)=a+b*z_t+c*ERC_t+error` across training fires with shrinkage. ERC is explicitly a dryness-related covariate, not observed fuel moisture. Every fire/day contributes one temporal row regardless of tile count. `expm1(predicted z)` is a transformed central prediction, not generally the mean count. Empirical residual smearing on the count scale supplies a mean, bounded by the remaining candidate capacity. Short records do not support free per-fire AR models.

Allocate the expected count `m` by solving `sum(sigmoid(logit(p_i)+offset))=m`. This preserves within-event/day ordering and soft probabilities. It can change ranking across different days, and it is not guaranteed to improve AP or calibration. Count forecasts and uncertainty should also be assessed on held-out fires if the module is developed further. The current implementation supplies a mean, not calibrated forecast intervals.

## Optional modules and dependencies

W is not independent of P: it needs a spread simulator accepting wind trajectories. A Gaussian OU process on speed permits negative speeds; model signed east/north components (or a justified transformed magnitude) instead. For each component, use the exact OU transition with decay `exp(-theta*dt)` and innovation variance `sigma_w^2*(1-exp(-2*theta*dt))/(2*theta)`; handle theta zero by its Brownian limit. Daily layers cannot identify hourly OU dynamics. Acquire a separate, time-aligned hourly source and fit only training periods. Time-varying wind requires a path-dependent simulation or a disclosed constant-effective-drift approximation; plugging an arbitrary average into the constant-drift hitting formula is not exact. Check Monte Carlo convergence instead of assuming 200 paths suffice.

N is an optional small U-Net extension after the common loader, masks and evaluation are stable. P-derived inputs to a hybrid model must be fitted only on training fires. Rotations/flips must transform wind and aspect consistently. All variants must preserve the same inference domain and mask.

## Scope and reproducibility

Implemented now: B0, B1, P, T+B1; original GeoTIFF adapter; chronological splits; probability maps; AP/Brier; fire bootstrap; model freezing; synthetic demo; regression tests; CI. Not implemented: hourly wind ingestion, W, neural training, physical Rothermel fuel modeling, real-time forecasting or deployment. The supplied dataset has not been downloaded or used to fit a real-data model during this implementation. No real-data skill is claimed.

The original illustrative figures are conceptual only. Their “burn” labels should be read in light of the target distinction above; the wind-speed panel does not fix the negative-support problem of a Gaussian speed process. The milestone diagram's claim that all modules can be built independently is limited by the dependencies described here.
