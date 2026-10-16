"""Baselines and two mathematical modules with explicit numerical limits."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import erfcx, expit, logit, ndtr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def first_passage(distance, rate, sigma, hours=24.):
    """P(sup_{0<=s<=t} [R*s + sigma*W_s] >= d), for nonnegative R.

    Units: d metres, R metres/hour, sigma metres/sqrt(hour), t hours.
    The erfcx identity avoids multiplying an overflowing exponential by zero.
    This is a hitting probability, not probability of an active fire at time t.
    """
    d, r, s = np.broadcast_arrays(np.asarray(distance, float),
                                 np.asarray(rate, float), np.asarray(sigma, float))
    if not np.isfinite(hours) or hours < 0:
        raise ValueError("hours must be finite and nonnegative")
    if np.any(np.isnan(d) | (d < 0)) or np.any(~np.isfinite(r) | (r < 0)) or np.any(~np.isfinite(s) | (s < 0)):
        raise ValueError("Require d>=0 (infinity allowed), finite R>=0 and sigma>=0")
    result = np.zeros(d.shape, dtype=float)
    result[d == 0] = 1.
    if hours == 0:
        return result
    deterministic = (s == 0) & np.isfinite(d)
    result[deterministic] = (r[deterministic] * hours >= d[deterministic]).astype(float)
    stochastic = (s > 0) & (d > 0) & np.isfinite(d)
    dd, rr, ss = d[stochastic], r[stochastic], s[stochastic]
    scale = ss * np.sqrt(hours)
    a = (rr * hours - dd) / scale
    b = (dd + rr * hours) / (scale * np.sqrt(2.))
    with np.errstate(over="ignore", under="ignore"):
        result[stochastic] = ndtr(a) + .5 * np.exp(-.5 * a * a) * erfcx(b)
    return np.clip(result, 0., 1.)


class LogisticBaseline:
    """B1: imputation and scaling learned on training data only.

    Unweighted Bernoulli loss preserves the empirical class prior. Uniform
    reservoir sampling is allowed; positive oversampling is not used.
    """
    def fit(self, x, y):
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Training must contain both positive and negative labels")
        self.pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
            StandardScaler(), LogisticRegression(max_iter=1500, C=1.0))
        self.pipeline.fit(x, y)
        return self

    def predict(self, x):
        return self.pipeline.predict_proba(x)[:, 1]


class StochasticFront:
    """P: pooled isotropic constant-drift research model, fitted on training only.

    A single effective rate avoids pretending MODIS cover is a Rothermel fuel
    model. Bernoulli composite likelihood is used; pixels are not independent.
    No active source => zero probability. This model cannot model new ignitions.
    """
    def fit(self, distance, y):
        d, y = np.asarray(distance, float), np.asarray(y, float)
        keep = np.isfinite(d) & (d > 0)
        if not keep.any() or len(np.unique(y[keep])) != 2:
            raise ValueError("P needs finite source distances and both classes")
        d, y = d[keep], y[keep]

        def objective(theta):
            rate, sigma = np.exp(theta)
            p = np.clip(first_passage(d, rate, sigma), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(p) + (1-y) * np.log1p(-p))

        result = minimize(objective, np.log([15., 100.]), method="L-BFGS-B",
                          bounds=[(np.log(.001), np.log(3000.)), (np.log(.1), np.log(10000.))])
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"P optimization failed: {result.message}")
        self.rate, self.sigma = np.exp(result.x)
        self.training_loss = float(result.fun)
        return self

    def predict(self, distance):
        return first_passage(distance, self.rate, self.sigma)


class GrowthModel:
    """T: pooled ridge ARX(1) on log1p counts, with residual smearing.

    Fit across training fires (one row per event/day), not one unstable model
    per short fire. Dryness here is an explicit ERC proxy, not fuel moisture.
    """
    @staticmethod
    def design(count, dryness):
        count, dryness = np.broadcast_arrays(np.asarray(count, float), np.asarray(dryness, float))
        if np.any(~np.isfinite(count) | (count < 0)):
            raise ValueError("Counts must be finite and nonnegative")
        return np.column_stack([np.log1p(count.ravel()), dryness.ravel()])

    def fit(self, count, dryness, next_count):
        y = np.asarray(next_count, float)
        if len(y) < 3 or np.any(~np.isfinite(y) | (y < 0)):
            raise ValueError("Need at least three valid event/day transitions")
        x = self.design(count, dryness)
        self.pipeline = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), Ridge(alpha=10.))
        self.pipeline.fit(x, np.log1p(y))
        self.residuals = np.log1p(y) - self.pipeline.predict(x)
        return self

    def predict(self, count, dryness, capacity):
        cap = np.broadcast_to(np.asarray(capacity, float), np.shape(count)).ravel()
        if np.any(~np.isfinite(cap) | (cap < 0)):
            raise ValueError("Capacity must be finite and nonnegative")
        mu = self.pipeline.predict(self.design(count, dryness))
        # Empirical smearing, truncating each draw to feasible support, handles
        # zeros and gives a mean on the count scale (exp(mu)-1 is a median).
        draws = np.expm1(np.minimum(mu[:, None] + self.residuals, np.log1p(cap)[:, None]))
        draws = np.clip(draws, 0, cap[:, None])
        return draws.mean(axis=1)


def match_expected_count(probability, expected):
    """Shift log odds so probabilities sum to a forecast count; retain ordering.

    This is an allocation heuristic, not a proof of calibration. Unlike top-k,
    it retains soft predictions for AP and Brier evaluation.
    """
    p = np.asarray(probability, float)
    if np.any(~np.isfinite(p) | (p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite in [0,1]")
    if not np.isfinite(expected) or not 0 <= expected <= p.size:
        raise ValueError("Expected count must lie in [0, candidate count]")
    if expected == 0:
        return np.zeros_like(p)
    if expected == p.size:
        return np.ones_like(p)
    logits = logit(np.clip(p.ravel(), 1e-12, 1 - 1e-12))
    shift = brentq(lambda b: expit(logits + b).sum() - expected, -100, 100)
    return expit(logits + shift).reshape(p.shape)
