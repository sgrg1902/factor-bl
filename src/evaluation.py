"""Performance statistics and the inference protocol.

The M5 reviews reshaped this module in two ways.

* The **headline** is not a raw Sharpe ratio.  It is the information ratio of
  each cell's value added over its *own* neutral-view control, differenced
  between cells: ``dIR = IR(B - ctrl_B) - IR(A - ctrl_A)``.  The zero-skill
  placebo in M5 showed the factor arm wins on raw Sharpe by construction,
  because asset views trade more for the same forecast noise, so a raw
  comparison measures the structure's trading footprint rather than the
  information in the views.
* Because the power analysis put the minimum detectable ``dIR`` at roughly 0.7
  to 1.0 over fifteen years, the **forecast-level** tests carry the primary
  statistical weight and the portfolio difference is reported as an effect
  size with an interval.  Clark-West is the right test against a zero-forecast
  nested benchmark; Diebold-Mariano compares two non-nested forecasts of the
  same target, which is exactly the A-vs-D and C-vs-B comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERIODS_PER_YEAR = 252 / 5  # weekly rebalancing on a 5-trading-day grid


# --------------------------------------------------------------- portfolio

def annualised(returns: pd.Series, periods: float = PERIODS_PER_YEAR) -> dict[str, float]:
    """Headline portfolio statistics for a series of per-period returns."""
    r = returns.dropna()
    if len(r) < 2:
        return {k: float("nan") for k in
                ("cagr", "mean", "vol", "sharpe", "sortino", "max_drawdown", "calmar")}

    growth = float((1.0 + r).prod())
    years = len(r) / periods
    cagr = growth ** (1.0 / years) - 1.0 if growth > 0 else float("nan")

    mean = float(r.mean() * periods)
    vol = float(r.std(ddof=1) * np.sqrt(periods))
    downside = r[r < 0]
    dvol = float(downside.std(ddof=1) * np.sqrt(periods)) if len(downside) > 1 else np.nan

    curve = (1.0 + r).cumprod()
    drawdown = float((curve / curve.cummax() - 1.0).min())

    return {
        "cagr": cagr,
        "mean": mean,
        "vol": vol,
        "sharpe": mean / vol if vol > 0 else float("nan"),
        "sortino": mean / dvol if dvol and dvol > 0 else float("nan"),
        "max_drawdown": drawdown,
        "calmar": cagr / abs(drawdown) if drawdown < 0 else float("nan"),
        "var95": float(np.percentile(r, 5)),
        "cvar95": float(r[r <= np.percentile(r, 5)].mean()),
    }


def information_ratio(value_added: pd.Series,
                      periods: float = PERIODS_PER_YEAR) -> float:
    """Annualised mean over annualised standard deviation of value added."""
    v = value_added.dropna()
    if len(v) < 2:
        return float("nan")
    sd = v.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(v.mean() / sd * np.sqrt(periods))


def value_added(cell: pd.Series, control: pd.Series) -> pd.Series:
    """Per-period net return of a cell less that of its neutral-view control."""
    both = pd.concat([cell.rename("cell"), control.rename("ctrl")], axis=1).dropna()
    return both["cell"] - both["ctrl"]


def delta_ir(cell_a: pd.Series, ctrl_a: pd.Series,
             cell_b: pd.Series, ctrl_b: pd.Series) -> float:
    """The headline statistic."""
    return information_ratio(value_added(cell_b, ctrl_b)) - \
           information_ratio(value_added(cell_a, ctrl_a))


# ---------------------------------------------------------------- bootstrap

def stationary_bootstrap_indices(n: int, mean_block: float,
                                 rng: np.random.Generator,
                                 n_paths: int = 1) -> np.ndarray:
    """Politis-Romano stationary bootstrap index paths.

    Blocks of geometric length preserve the serial dependence in weekly
    portfolio returns, which an iid bootstrap would destroy.

    Returns an ``(n_paths, n)`` array, or ``(n,)`` when a single path is
    asked for, so existing single-path callers are unaffected.

    The construction is vectorised rather than looped.  Within a block the
    index just advances by one, so a whole path is determined by where the
    blocks start and what index each block starts at:

        idx[t] = (start_of_current_block + distance_into_block) mod n

    ``np.maximum.accumulate`` carries the most recent block start forward
    across each row, which replaces the sequential recurrence.  At 5,000
    resamples of 753 observations this is some three orders of magnitude
    faster than the element-by-element version, which matters because the
    headline is bootstrapped once per comparison per forecaster.
    """
    p = 1.0 / mean_block

    restart = rng.random((n_paths, n)) < p
    restart[:, 0] = True                       # every path starts a block

    positions = np.arange(n)
    # Index of the most recent restart at or before each t.
    block_start_at = np.where(restart, positions, -1)
    block_start_at = np.maximum.accumulate(block_start_at, axis=1)

    # The series position each block begins at.
    draws = rng.integers(0, n, size=(n_paths, n))
    starts = np.take_along_axis(draws, block_start_at, axis=1)

    offset = positions[None, :] - block_start_at
    idx = (starts + offset) % n
    return idx[0] if n_paths == 1 else idx


def bootstrap_delta_ir(va_a: pd.Series, va_b: pd.Series,
                       n_boot: int = 5000, mean_block: float = 10.0,
                       seed: int = 0) -> dict[str, float]:
    """Paired bootstrap interval and two-sided p-value for ``dIR``.

    The two value-added series are resampled with the *same* index path, which
    preserves their contemporaneous correlation -- they are driven by the same
    market weeks, so resampling them independently would overstate the
    uncertainty of their difference.
    """
    both = pd.concat([va_a.rename("a"), va_b.rename("b")], axis=1).dropna()
    a, b = both["a"].to_numpy(), both["b"].to_numpy()
    n = len(a)
    if n < 20:
        return {"delta_ir": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_value": float("nan"), "n": n}

    scale = np.sqrt(PERIODS_PER_YEAR)

    def ir(x):
        sd = x.std(ddof=1)
        return x.mean() / sd * scale if sd > 0 else np.nan

    observed = ir(b) - ir(a)
    rng = np.random.default_rng(seed)
    # All resamples at once; the same index path is applied to both series so
    # their contemporaneous correlation is preserved.
    idx = stationary_bootstrap_indices(n, mean_block, rng, n_paths=n_boot)
    sample_a, sample_b = a[idx], b[idx]

    def ir_rows(x):
        sd = x.std(ddof=1, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, x.mean(axis=1) / sd * scale, np.nan)

    draws = ir_rows(sample_b) - ir_rows(sample_a)
    draws = draws[np.isfinite(draws)]
    centred = draws - draws.mean()
    p_value = float(np.mean(np.abs(centred) >= abs(observed)))

    return {
        "delta_ir": float(observed),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "p_value": p_value,
        "n": n,
    }


def deflated_sharpe(sharpe: float, n_obs: int, n_trials: int,
                    skew: float = 0.0, kurtosis: float = 3.0,
                    periods: float = PERIODS_PER_YEAR) -> float:
    """Bailey and Lopez de Prado's deflated Sharpe ratio.

    Converts an annualised Sharpe into the probability that it exceeds what
    the best of ``n_trials`` independent strategies would produce by chance.
    """
    if not np.isfinite(sharpe) or n_obs < 10 or n_trials < 1:
        return float("nan")

    sr = sharpe / np.sqrt(periods)                     # per-period
    euler = 0.5772156649
    if n_trials > 1:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0 = (1.0 - euler) * z1 + euler * z2
        sr0 = sr0 * np.sqrt(1.0 / (n_obs - 1))          # expected max under the null
    else:
        sr0 = 0.0

    denominator = np.sqrt(1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2)
    if denominator <= 0:
        return float("nan")
    statistic = (sr - sr0) * np.sqrt(n_obs - 1) / denominator
    return float(stats.norm.cdf(statistic))


# ----------------------------------------------------------- forecast level

def out_of_sample_r2(forecast: pd.DataFrame, realised: pd.DataFrame) -> float:
    """R-squared against a zero forecast, pooled across the cross-section.

    The Gu-Kelly-Xiu convention: a zero benchmark rather than a historical
    mean, because the historical mean is itself estimated and tends to flatter
    a model that shrinks towards it.
    """
    both = forecast.align(realised, join="inner")
    f, y = both[0].to_numpy().ravel(), both[1].to_numpy().ravel()
    mask = np.isfinite(f) & np.isfinite(y)
    f, y = f[mask], y[mask]
    if len(y) == 0:
        return float("nan")
    return float(1.0 - np.sum((y - f) ** 2) / np.sum(y ** 2))


def newey_west_se(series: np.ndarray, lag: int = 4) -> float:
    """Newey-West standard error of the mean of a serially dependent series."""
    n = len(series)
    centred = series - series.mean()
    variance = float(np.mean(centred ** 2))
    for h in range(1, min(lag, n - 1) + 1):
        variance += 2.0 * (1.0 - h / (lag + 1.0)) * float(
            np.mean(centred[h:] * centred[:-h]))
    return float(np.sqrt(max(variance, 1e-20) / n))


def clark_west(forecast: pd.DataFrame, realised: pd.DataFrame,
               lag: int = 4) -> dict[str, float]:
    """Clark-West test against the nested zero forecast, clustered by date.

    The adjusted statistic corrects for the fact that a larger model is
    penalised under the null by the noise in its extra parameters, which makes
    a plain Diebold-Mariano test against a nested benchmark undersized.

    The inference here was wrong in the M6 draft and is corrected.  That
    version pooled every industry-date pair and treated the resulting 24,120
    observations as independent.  They are not: the Clark-West term has an
    average pairwise cross-sectional correlation of about 0.6 across the
    thirty industries, because industries move together.  Pooling therefore
    understated the standard error by roughly a factor of four and turned a
    marginal result into an apparently overwhelming one.

    We now average the adjusted term across the cross-section on each date --
    which is the unit that is plausibly independent through time -- and apply
    a Newey-West correction for the mild autocorrelation that remains from
    overlapping five-day targets.  The pooled statistic is still reported
    alongside, labelled as invalid, so the size of the correction is visible
    rather than silently applied.

    Note that the correction bites unevenly by construction: factor portfolios
    are mutually orthogonal, so the pooled test was already close to correctly
    sized for the factor targets, while it was badly inflated for industries.
    """
    f_df, y_df = forecast.align(realised, join="inner")
    keep = y_df.notna().all(axis=1) & f_df.notna().all(axis=1)
    f, y = f_df[keep].to_numpy(), y_df[keep].to_numpy()
    if len(y) < 30:
        return {"statistic": float("nan"), "p_value": float("nan"),
                "n_dates": int(len(y)), "statistic_pooled_invalid": float("nan"),
                "inflation": float("nan")}

    # f_hat = (y - 0)^2 - [(y - f)^2 - (0 - f)^2]
    adjusted = y ** 2 - ((y - f) ** 2 - f ** 2)

    per_date = adjusted.mean(axis=1)
    statistic = per_date.mean() / newey_west_se(per_date, lag)

    flat = adjusted.ravel()
    pooled = flat.mean() / (flat.std(ddof=1) / np.sqrt(len(flat)))
    clustered_iid = per_date.mean() / (per_date.std(ddof=1) / np.sqrt(len(per_date)))

    return {
        "statistic": float(statistic),
        "p_value": float(1.0 - stats.norm.cdf(statistic)),   # one-sided
        "n_dates": int(len(per_date)),
        "statistic_pooled_invalid": float(pooled),
        "inflation": float(pooled / clustered_iid) if clustered_iid else float("nan"),
    }


def diebold_mariano(forecast_a: pd.DataFrame, forecast_b: pd.DataFrame,
                    realised: pd.DataFrame, lag: int = 4) -> dict[str, float]:
    """Diebold-Mariano test of equal squared-error accuracy on a shared target.

    Used for the target comparisons, where the two forecasts are non-nested
    and predict the same thing: A against D on industry returns, and C against
    B on factor returns.  The long-run variance uses a Newey-West correction
    because five-day targets sampled weekly overlap very little but the errors
    are still mildly autocorrelated.
    """
    fa, _ = forecast_a.align(realised, join="inner")
    fb, y = forecast_b.align(realised, join="inner")
    common = fa.index.intersection(fb.index).intersection(y.index)
    fa, fb, y = fa.loc[common], fb.loc[common], y.loc[common]

    ea = (y.to_numpy() - fa.to_numpy()) ** 2
    eb = (y.to_numpy() - fb.to_numpy()) ** 2
    loss = ea - eb
    # Drop dates whose target has not matured yet, before averaging across the
    # cross-section, so an all-NaN row never reaches the mean.
    usable = np.isfinite(loss).any(axis=1)
    d = np.nanmean(loss[usable], axis=1)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": n}

    dbar = d.mean()
    gamma0 = np.mean((d - dbar) ** 2)
    long_run = gamma0
    for h in range(1, min(lag, n - 1) + 1):
        cov = np.mean((d[h:] - dbar) * (d[:-h] - dbar))
        long_run += 2.0 * (1.0 - h / (lag + 1.0)) * cov
    long_run = max(long_run, 1e-18)

    statistic = dbar / np.sqrt(long_run / n)
    return {"statistic": float(statistic),
            "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(statistic)))),
            "n": int(n),
            "mean_loss_diff": float(dbar)}


def forecast_diagnostics(forecast: pd.DataFrame, realised: pd.DataFrame) -> dict[str, float]:
    """Hit rate, information coefficient and the attenuation slope.

    The slope of realised on forecast is the attenuation check: a model
    trained on squared error shrinks its predictions towards the mean, so a
    slope well above one means the forecast has the right sign but is too
    small in magnitude -- which matters because Black-Litterman reads the
    magnitude, not just the sign.
    """
    both = forecast.align(realised, join="inner")
    f, y = both[0].to_numpy().ravel(), both[1].to_numpy().ravel()
    mask = np.isfinite(f) & np.isfinite(y)
    f, y = f[mask], y[mask]
    if len(y) < 30:
        return {"hit_rate": float("nan"), "ic": float("nan"), "slope": float("nan")}

    slope = float(np.polyfit(f, y, 1)[0]) if np.std(f) > 0 else float("nan")
    return {
        "hit_rate": float(np.mean(np.sign(f) == np.sign(y))),
        "ic": float(np.corrcoef(f, y)[0, 1]) if np.std(f) > 0 else float("nan"),
        "slope": slope,
        "forecast_sd": float(np.std(f)),
        "realised_sd": float(np.std(y)),
        "n": int(len(y)),
    }
