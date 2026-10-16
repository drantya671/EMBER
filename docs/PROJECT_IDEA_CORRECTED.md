

Environmental Model for Burn Evaluation and Risk

EMBER

(This names only purpose is to create a cool acronym, feel free to change the contents and direction of this project, let’s just keep it actionable and pragmatic. This is a group project so if everyone works only during the classes that’s 300 man hours, enough to create something CV worthy.)

## OVERVIEW

EMBER tries to guess where new active-fire detections will appear in the next daily observation window. We cut the map around a fire into small squares called pixels (nominally 375 m wide). For every eligible pixel the model gives a number between 0 and 1: how likely that pixel is detected as active fire tomorrow, having no earlier detection in the available event record. We know today’s fire detections, the shape of the land, land cover and available weather. This is a noisy detection target, not verified physical spread or burned area.

We start with very simple guesses and add one mathematical model/technique at a time. Every model is scored the same way on fires it has never seen.



Data: US fires from 2018 to 2021 (the ready-made WildfireSpreadTS dataset). 



Satellites miss fire under smoke and clouds, so the “truth” is a bit noisy. Dealing with that is a chance to show our data cleaning skills.

## GOALS

Build a clean dataset: for every fire and day, one or more non-overlapping map tiles with fire detections, terrain, land cover and weather.

Build two simple baselines (very simple models). A fancy model that cannot beat them is not worth it.

Build at least two of the math modules P, T, W, N (section 4). We choose them by interest, respecting T’s spatial-model dependency and W’s spread-simulator dependency.

Score everything the same way, then write down honestly what worked and what did not.

## SPECIFICATIONS

## 1. Dictionary

A tile is a block of up to 128 × 128 pixels (nominally about 48 km wide for a full tile) cut from an event frame. One fire and day can have several non-overlapping tiles, with smaller tiles at the edges. 

A new pixel has an active-fire detection tomorrow and no earlier detection in the available event record. This does not establish that it never burned before. 

It is what we guess; pixels with any prior detection in the available event record are excluded from the candidate and scoring mask. 

Average precision (AP) is our main PR summary: it checks whether the new detected pixels sit near the top of the model’s list (1 is perfect; the no-skill reference is the positive fraction). AP is reported as undefined when there are no positives; Brier is still reported. AP is not the same numerical convention as trapezoidal PR area.

## 2. Data

- **Fire map for each day** — Where from: WildfireSpreadTS (NASA FIRMS satellite detections); Pixel size: 375 m

- **Land cover proxy** — Where from: MODIS MCD12Q1 IGBP land-cover classes; not Rothermel fuel models; Pixel size: 500 m

- **Height of the land, slope** — Where from: SRTM elevation, with derived slope and aspect; Pixel size: 30 m

- **Daily wind, temperature, specific humidity, rain; separate forecast layers** — Where from: GRIDMET daily weather and GFS forecasts; hourly ERA5-Land is a separate optional source; Pixel size: about 4.6 km for GRIDMET; about 27.8 km for GFS

- **Daily count of new detections for each fire** — Where from: Computed: number of newly detected pixels per day, not total burned area; Pixel size: per fire



First job (Track A): read the dataset documentation (Zenodo, 48.4 GB), list which layers it really contains, and start the download on day 1. (I know very interesting)

## 3. Tiles and splits

•Use the dataset’s aligned grid and verify its georeferencing, cut non-overlapping tiles around each fire (a big fire gets several), and retain negative days. Compute distance and direction features before cutting tiles. Fit preprocessing on training fires only. Start with unweighted loss and uniform pixel sampling; weighted or class-balanced variants need probability calibration checks.

•Split by fire and year, never by random tile: 

train 2018 and 2019, tune 2020, test once on 2021. 

Tiles of one fire look alike, so a random split lets the model cheat/produce nonsense results.

## 4. Proposed Models

Spatial models use the same target and scoring mask. T forecasts one count per whole fire and day and needs B1 or P to allocate probabilities; W needs P or another spread simulator. These dependencies constrain the order of work.

- **B0** — Model: Copy today; Idea in plain words: Tomorrow looks like today. On the new-detection mask this is all zeros; it is a null reference.; Math: none; Level: easy

- **B1** — Model: Logistic regression; Idea in plain words: Add up clues (distance to fire, wind, slope, fuel, dryness), squash the sum into a chance from 0 to 1.; Math: probability; Level: easy

- **P** — Model: Random-walk front; Idea in plain words: Fire edge moves at an average speed plus random wiggle.; Math: stochastic calculus; Level: medium

- **T** — Model: Fire growth in time; Idea in plain words: Guess how many new detections appear tomorrow from the last days, then allocate a whole-fire count with a spatial model.; Math: time series; Level: medium

- **W** — Model: Random wind; Idea in plain words: Simulate many possible vector-wind trajectories, run a compatible spread simulation, average the maps.; Math: random process; Level: harder

- **N** — Model: U-Net; Idea in plain words: A neural network: tile in, probability map out. Hybrid option: also feed it the P maps. Simple option: a small U-Net.; Math: machine learning; Level: harder



Module P: the fire edge as a random walk (possible spoilers for the time series lectures)

Let X be a one-dimensional effective front displacement toward one pixel. In the basic model its drift R and diffusion σ are constant over the prediction window. A possible extension makes R depend on fuel, moisture, wind and slope using an empirical heuristic, not the full Rothermel rule. On top of that it wiggles:

dX = R dt + σ dW          optional extension: R = R0[fuel] · e^(−c · moisture) · (1 + wind effect + slope effect)

X: how far the fire edge has travelled toward one pixel, in metres.

dX: stochastic increment of X, not an ordinary derivative.

dt: self explanatory.

R: the average speed of the fire edge (metres per hour).

σ (sigma): how strongly the edge wiggles randomly. A bigger σ makes the edge less predictable (metres per square root of hour).

dW: the random push in that moment. W is a Brownian motion (a random walk), and dW is its tiny random step. It can be positive or negative, and on average it is zero.

Wind and slope only count if they point toward the pixel. 

A pixel at distance d burns the first time X reaches d. 



The chance that this happens within 24 hours has a known formula (first passage time of Brownian motion + drift):

P(burn) = Φ( (24R − d) / (σ·sqrt(24)) ) + e^(2Rd/σ²) · Φ( (−24R − d) / (σ·sqrt(24)) )

Φ is the normal distribution function (scipy.stats.norm.cdf). 

Other symbols in the P(burn) formula:

P(burn): the first-arrival probability within 24 hours under this idealized process; not the probability of active fire at exactly 24 hours or of a satellite detection.

d: the distance from the pixel to the nearest current active-fire detection, in metres. If there is no source, this spread-only model returns zero.

24: the 24 hours we predict ahead.

24R: how far the fire edge travels in 24 hours on average.

24R − d: how far past the pixel the edge gets on average. If it is negative, the edge falls short of the pixel.

σ·sqrt(24): the typical size of the random wiggle after 24 hours.

(24R − d) / (σ·sqrt(24)): that gap measured in typical wiggles. The bigger it is, the closer the first Φ gets to 1.

e^(2Rd/σ²): a correction factor from the maths of random walks. It counts the paths that reach the pixel and then wander back.

σ²: σ times σ.

Symbols in the formula for R (the first formula above):

R0[fuel]: the base speed for one fuel type, such as grass or forest. Each fuel group gets its own number.

e^(−c · moisture): slows the fire down when the fuel is wet. e is Euler's number, and c is a nonnegative moisture effect coefficient. Moisture must be an explicitly defined measurement or proxy, not silently replaced with dryness, ERC or specific humidity.

wind effect: a number of 0 or more. It grows when the wind blows toward the pixel.

slope effect: a number of 0 or more. It grows when the ground rises toward the pixel.

If the wind or slope points away from the pixel, its effect is 0.

With σ = 0 you get the plain rule “reaches the pixel if 24R is at least d”; a bigger σ makes it fuzzier (figure, b). Start with one pooled R and σ, fitted on training fires by Bernoulli composite likelihood (scipy.optimize?). Use a numerically stable log-CDF or erfcx form for the exponential-CDF product. Physical-speed comparisons with Global Fire Atlas need matched definitions and independent validation. 

Simple version: σ = 0, one pooled R. Fuel-specific rates require enough data and valid fuel categories; MODIS cover is only a proxy.



Here’s some visualization of how the data may look, !not based on real data!.

![Original conceptual illustration](figures/fig1.png)

The first-passage plots illustrate arrival, not next-day active detection. Original image labels are retained; no numerical validation can be inferred from these illustrations.



Module T: how much burns tomorrow (time series)

For every fire we count the new detected pixels each day, once across all its tiles. That is a time series y(t). Fires grow in bursts, and zero counts occur, so we use log1p and a pooled regularized AR(1) model with one outside input, today’s defined dryness proxy D(t):

log(1 + y(t+1)) = a + b · log(1 + y(t)) + c · D(t) + noise

y(t): the number of newly detected pixels on day t, relative to the available earlier event record.

t+1: tomorrow.

log: the natural logarithm; adding 1 makes zero counts valid. We use it because fires grow in bursts, and the log makes the numbers calmer.

a: a constant base level.

b: how much today's size carries over to tomorrow. Close to 1 means a strong carry-over, and close to 0 means almost none.

D(t): an explicitly defined dryness proxy available on day t, such as ERC. This is the one outside input, not a direct fuel-moisture measurement.

c: how strongly dryness changes tomorrow's growth. This is a different c from the one in module P.

noise: self explanatory.

I think it can be fit with statsmodels. Fit across training fires with shrinkage. Transform back with residual smearing or a justified distributional correction, and cap the count by eligible pixels. Then B1 or P allocates the expected whole-fire count by a common log-odds shift, retaining soft probabilities. Top-k is only for a separate hard-map decision, not probability scoring. Prediction ranges need held-out coverage checks (figure, d). 



Simple version: tomorrow’s growth = today’s growth. Most fires last only a few days, so this model should be rather constrained in its use.



Module W: wind as a random process

Signed hourly eastward and northward wind components can wander around their means. Model components with the Ornstein-Uhlenbeck process; a Gaussian process on nonnegative speed would allow impossible negative speeds: (Basically random walk with drift towards the mean.)

dU = θ (μ − U) dt + σ_w dW

U: one signed wind component right now; use separate eastward and northward components.

dU: the tiny change in wind speed during a tiny moment.

μ (mu): the average signed wind component that the process keeps returning to.

θ (theta): how fast the wind is pulled back toward μ. A big θ means it returns quickly.

(μ − U): how far the wind is from its average. Above average it is negative and pulls the wind down; below average it is positive and pulls it up.

dt and dW: the same as in module P, a tiny time step and a random push.

σ_w: how strong the random push is for the wind. This is a different σ from the one in module P.

Fit θ, μ and σ_w on separately acquired, aligned hourly training-period wind, using the exact OU transition. Daily WildfireSpreadTS layers cannot identify this hourly process. Simulate vector-wind trajectories and check Monte Carlo convergence. Time-varying drift needs path simulation; a daily-average substitution into Module P is an approximation. The figure’s speed curve is illustrative only (figure, e). This is by far the hardest module to implement and understand.

Simple version: one fixed average wind, which is just Module P.



## ![Original synthetic growth and wind illustration](figures/fig2.png)

The Gaussian wind process must model signed components; the original speed panel is only illustrative.

5. How we score

•Scores: AP on the common new-detection candidate mask, plus the Brier score (average squared error of the probabilities, lower is better). Low-confidence detections were already filtered by the dataset authors; do not invent a confidence layer. Nondetection is not confirmed absence of fire. Error bars: bootstrap over fires (redraw whole fires with replacement), never over pixels. Report no-positive AP as undefined and retain those cases for Brier.

•Rules: same tiles, splits and scoring code for everybody. The 2021 test is used once, at the end. A module counts as helpful only if it beats B1 on 2020.

## 6. Tools and limits

Tools: Python 3.11 with uv, numpy, pandas, matplotlib, Git and GitHub, Jupyter (exploring only); rasterio, xarray, h5py, requests, cdsapi for data; scikit-learn, scipy, statsmodels for B1, P, T, W; PyTorch and Lightning for N. 



Limits: satellite detections are a noisy approximation of the real fire edge, also source weather is much coarser than the nominal 375 m grid, US fires only, and the proposed speed rule is empirical rather than a full Rothermel model. Retrospective product latency, overlapping event extents and observation gaps require further checks before operational use.

## MILESTONES

![Original milestone diagram](figures/fig3.png)

T depends on a spatial model and W depends on a compatible spread simulator; the modules are not fully independent.

Only the checkpoints are fixed (diagram). The order of work in between is free. The bulk fits in about 6 weeks (about 1.5 months). Of course this is up to discussion, however it is in our best interest to front load this project due to erasmus and other harder classes.



Idk let me know how you feel about this. Thx.
