"""Unit tests for the engine.

These exist because the M5 peer review found a real inconsistency between what
the report claimed and what the code did.  Every claim the report makes about
the machinery is asserted here, so a reader can check the claim by running the
tests rather than by trusting the prose.

Run with:  python -m pytest tests/ -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.black_litterman import (equilibrium_prior, ewma_covariance,
                                 neutral_views, optimise, posterior)
from src.factors import (FactorEstimator, basis_transfer, count_factors_above_edge,
                         mp_upper_edge)
from src.features import (Standardiser, build_sequences, forward_returns,
                          split_with_embargo)
from src.views import OmegaEstimator, build_p, build_q, prior_view_variance


# ----------------------------------------------------------------- fixtures

@pytest.fixture
def toy_market():
    """A small factor-driven market with a known covariance structure."""
    rng = np.random.default_rng(7)
    n_days, n_assets, n_factors = 1200, 12, 3
    # Orthogonal loading directions of decreasing but still detectable
    # strength, so the noise-edge count has three real factors to recover and
    # the first one is a same-signed market mode.
    basis, _ = np.linalg.qr(rng.normal(size=(n_assets, n_factors)))
    loadings = basis * np.array([3.0, 1.6, 1.3])
    loadings[:, 0] = np.abs(loadings[:, 0])
    factors = rng.normal(scale=0.01, size=(n_days, n_factors))
    noise = rng.normal(scale=0.004, size=(n_days, n_assets))
    returns = factors @ loadings.T + noise
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    frame = pd.DataFrame(returns, index=dates,
                         columns=[f"I{i:02d}" for i in range(n_assets)])
    return frame


# ------------------------------------------------- Black-Litterman identities

def test_neutral_views_leave_the_posterior_mean_at_the_prior(toy_market):
    """Q = P Pi must reproduce Pi exactly, for any P and any Omega.

    This is the identity the neutral-view control rests on.
    """
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    w_mkt = np.full(n, 1.0 / n)
    pi = equilibrium_prior(sigma, w_mkt, lam=2.5)

    rng = np.random.default_rng(1)
    for k in (1, 3, n):
        p = rng.normal(size=(k, n))
        omega = np.abs(rng.normal(size=k)) + 0.01
        q = neutral_views(p, pi)
        result = posterior(pi, sigma, 0.05, p, q, omega)
        assert np.allclose(result.mu, pi, atol=1e-10), f"k={k}"


def test_neutral_views_still_change_the_posterior_covariance(toy_market):
    """The control is necessary precisely because Sigma_BL depends on P.

    If the covariance were unaffected by the view structure there would be no
    structural tilt to subtract and the control would be redundant.
    """
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    pi = equilibrium_prior(sigma, np.full(n, 1.0 / n), lam=2.5)

    p_asset = np.eye(n)
    p_factor = np.random.default_rng(3).normal(size=(3, n))
    omega_a = np.full(n, 1e-4)
    omega_f = np.full(3, 1e-4)

    a = posterior(pi, sigma, 0.05, p_asset, neutral_views(p_asset, pi), omega_a)
    f = posterior(pi, sigma, 0.05, p_factor, neutral_views(p_factor, pi), omega_f)

    assert np.allclose(a.mu, pi) and np.allclose(f.mu, pi)
    assert not np.allclose(a.sigma_bl, f.sigma_bl)


def test_weight_tilt_is_a_combination_of_the_view_portfolios(toy_market):
    """The He-Litterman property, stated correctly.

    It is tempting to say "the active tilt lies in the row space of P", and
    the M5 report said something close to it.  That is false of the posterior
    *mean*: from the Woodbury identity,

        mu - Pi = tau Sigma P' (Omega + tau P Sigma P')^-1 (Q - P Pi),

    which carries a leading ``Sigma`` and so is generally outside span(P').
    What *is* in span(P') is the unconstrained **weight** tilt, because the
    optimiser applies ``(lambda Sigma)^-1`` and cancels that ``Sigma``:

        w - w_mkt = (tau/lambda) P' (Omega + tau P Sigma P')^-1 (Q - P Pi).

    So the views move the portfolio only along the view portfolios, but they
    move the expected-return vector in other directions too.  The report now
    states the property this way.
    """
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    lam, tau = 2.5, 0.05
    pi = equilibrium_prior(sigma, np.full(n, 1.0 / n), lam=lam)

    rng = np.random.default_rng(11)
    p = rng.normal(size=(3, n))
    q = neutral_views(p, pi) + rng.normal(scale=1e-3, size=3)
    mu = posterior(pi, sigma, tau, p, q, np.full(3, 1e-4)).mu

    # The mean tilt is NOT confined to span(P').
    mean_tilt = mu - pi
    mean_residual = mean_tilt - p.T @ np.linalg.solve(p @ p.T, p @ mean_tilt)
    assert np.linalg.norm(mean_residual) > 1e-12

    # The unconstrained weight tilt IS, whichever covariance the optimiser uses.
    result = posterior(pi, sigma, tau, p, q, np.full(3, 1e-4))
    w_mkt = np.full(n, 1.0 / n)

    # With the prior covariance the baseline is the market portfolio itself.
    w_star = np.linalg.solve(lam * sigma, result.mu)
    tilt = w_star - w_mkt
    residual = tilt - p.T @ np.linalg.solve(p @ p.T, p @ tilt)
    assert np.linalg.norm(residual) < 1e-8 * np.linalg.norm(tilt)

    # And in the exact He-Litterman form the report quotes,
    #     w* = (w_eq + P' Lambda) / (1 + tau),
    # using the posterior covariance in the optimiser.
    w_star = np.linalg.solve(lam * result.sigma_bl, result.mu)
    combination = w_star * (1.0 + tau) - w_mkt
    residual = combination - p.T @ np.linalg.solve(p @ p.T, p @ combination)
    assert np.linalg.norm(residual) < 1e-8 * np.linalg.norm(combination)


def test_more_confident_views_move_the_posterior_further(toy_market):
    """Shrinking Omega must move mu away from Pi and towards the view."""
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    pi = equilibrium_prior(sigma, np.full(n, 1.0 / n), lam=2.5)
    p = np.eye(n)
    q = pi + 0.01

    far = posterior(pi, sigma, 0.05, p, q, np.full(n, 1e-2)).mu
    near = posterior(pi, sigma, 0.05, p, q, np.full(n, 1e-8)).mu
    assert np.linalg.norm(near - q) < np.linalg.norm(far - q)


# --------------------------------------------------------------- optimiser

def test_optimiser_respects_budget_and_cap(toy_market):
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    mu = np.random.default_rng(5).normal(scale=0.01, size=n)
    w = optimise(mu, sigma, lam=2.5, cap=0.25, long_only=True)
    assert abs(w.sum() - 1.0) < 1e-8
    assert w.min() >= -1e-8
    assert w.max() <= 0.25 + 1e-8


def test_ewma_covariance_is_positive_semidefinite(toy_market):
    cov = ewma_covariance(toy_market.to_numpy(), span=180, horizon=5)
    eigenvalues = np.linalg.eigvalsh(cov)
    assert eigenvalues.min() > 0
    assert np.allclose(cov, cov.T)


# ----------------------------------------------------------------- factors

def test_factor_rows_have_unit_gross_exposure(toy_market):
    """Every row is normalised to unit L1, including the market row."""
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    gross = np.abs(basis.loadings).sum(axis=1)
    assert np.allclose(gross, 1.0)


def test_first_factor_row_is_not_dollar_neutral(toy_market):
    """The claim the M5 reviewer challenged, settled by measurement.

    Factor 1 is a market mode with same-signed loadings, so its weights sum to
    roughly one; the later rows are close to dollar-neutral.  The report must
    say this rather than calling every row dollar-neutral.
    """
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    exposures = basis.row_exposures()
    assert abs(exposures[0]) > 0.5
    assert all(abs(e) < 0.5 for e in exposures[1:])


def test_alignment_keeps_factors_stable_across_windows(toy_market):
    """Without alignment the factor series flips sign; with it, it does not."""
    dates = toy_market.index[600::60]

    aligned = FactorEstimator(k=3, window=504)
    aligned_bases = [aligned.estimate(toy_market, d) for d in dates]

    cosines = []
    for prev, curr in zip(aligned_bases[:-1], aligned_bases[1:]):
        for i in range(3):
            a, b = prev.standardised[i], curr.standardised[i]
            cosines.append(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # Signed cosine near +1: the same object, not its mirror image.
    assert np.median(cosines) > 0.9
    assert min(cosines) > 0.0


def test_mp_edge_matches_its_definition():
    assert mp_upper_edge(30, 504) == pytest.approx((1 + np.sqrt(30 / 504)) ** 2)


def test_factor_count_recovers_planted_structure(toy_market):
    """Three planted factors should clear the noise edge."""
    count, eigenvalues, edge = count_factors_above_edge(toy_market)
    assert count == 3
    assert eigenvalues[2] > edge > eigenvalues[3]


def test_basis_transfer_is_exact_inside_the_factor_subspace(toy_market):
    """Errors carried across quarters must be mapped, not reinterpreted."""
    estimator = FactorEstimator(k=3, window=504)
    old = estimator.estimate(toy_market, toy_market.index[700])
    new = estimator.estimate(toy_market, toy_market.index[900])

    # A return vector that lies in the old factor subspace.
    coefficients = np.array([0.4, -0.2, 0.1])
    asset_return = np.linalg.pinv(old.loadings) @ coefficients

    direct = new.loadings @ asset_return
    mapped = basis_transfer(new, old) @ coefficients
    assert np.allclose(direct, mapped, atol=1e-10)


def test_pseudo_inverse_round_trips(toy_market):
    """P P^+ = I, so cell D's mapped views reproduce the factor views."""
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    assert np.allclose(basis.loadings @ basis.pseudo_inverse(), np.eye(3), atol=1e-10)


# ------------------------------------------------------- leakage and timing

def test_forward_returns_are_strictly_in_the_future(toy_market):
    """The target at t must not contain the return of day t."""
    fwd = forward_returns(toy_market, horizon=5)
    col = toy_market.columns[0]
    pos = 100
    expected = (1.0 + toy_market[col].iloc[pos + 1: pos + 6]).prod() - 1.0
    assert fwd[col].iloc[pos] == pytest.approx(expected)


def test_sequences_never_include_the_target_window(toy_market):
    """The last row of an input window is the formation date itself."""
    data = build_sequences(toy_market, toy_market, lookback=60, horizon=5)
    which = 50
    date = data.dates[which]
    expected = toy_market.loc[:date].tail(60).to_numpy(dtype=np.float32)
    assert np.allclose(data.x[which], expected)


def test_embargo_removes_the_overlapping_samples(toy_market):
    data = build_sequences(toy_market, toy_market, lookback=60, horizon=5)
    train, valid = split_with_embargo(data, validation_fraction=0.2, embargo=5)
    # Nothing in training may be within `embargo` samples of the validation set.
    assert train.dates.max() < valid.dates.min()
    gap = len(data) - len(train) - len(valid)
    assert gap == 5


def test_standardiser_is_fitted_on_training_data_only(toy_market):
    """The specific bug the peer review found in the M5 ridge benchmark.

    Fitting the scaler on the whole block lets the validation fold set the
    training scale.  Here the statistics must match the training split exactly
    and must differ from the whole-sample statistics.
    """
    data = build_sequences(toy_market, toy_market, lookback=60, horizon=5)
    train, _ = split_with_embargo(data, validation_fraction=0.2, embargo=5)

    scaler = Standardiser().fit(train)
    train_flat = train.x.reshape(-1, train.x.shape[-1])
    assert np.allclose(scaler.x_mean, train_flat.mean(axis=0))

    all_flat = data.x.reshape(-1, data.x.shape[-1])
    assert not np.allclose(scaler.x_mean, all_flat.mean(axis=0))


def test_standardiser_inverts_cleanly(toy_market):
    data = build_sequences(toy_market, toy_market, lookback=60, horizon=5)
    scaler = Standardiser().fit(data)
    assert np.allclose(scaler.inverse_y(scaler.transform_y(data.y)), data.y, atol=1e-6)


# -------------------------------------------------------------------- views

def test_cell_c_aggregates_asset_forecasts_into_factor_views(toy_market):
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    rhat = np.random.default_rng(2).normal(scale=0.01, size=toy_market.shape[1])
    assert np.allclose(build_q("C", rhat, None, basis), basis.loadings @ rhat)


def test_cell_d_maps_factor_forecasts_back_to_assets(toy_market):
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    ghat = np.array([0.01, -0.004, 0.002])
    q = build_q("D", None, ghat, basis)
    # Mapping back through P must recover the original factor views.
    assert np.allclose(basis.loadings @ q, ghat, atol=1e-10)


def test_p_matrices_have_the_expected_shapes(toy_market):
    estimator = FactorEstimator(k=3, window=504)
    basis = estimator.estimate(toy_market, toy_market.index[-1])
    n = toy_market.shape[1]
    assert build_p("asset", basis, n).shape == (n, n)
    assert build_p("factor", basis, n).shape == (3, n)


def test_omega_waits_for_enough_matured_errors(toy_market):
    """Before the minimum is reached Omega falls back to the prior variance."""
    sigma = np.cov(toy_market.to_numpy(), rowvar=False)
    p = np.eye(sigma.shape[0])
    fallback = prior_view_variance(p, sigma)

    est = OmegaEstimator(k=sigma.shape[0], tau=0.05, window=52, minimum=26)
    assert not est.ready()
    assert np.allclose(est.value(fallback), 0.05 * fallback)

    rng = np.random.default_rng(4)
    for _ in range(26):
        est.add(rng.normal(scale=0.01, size=sigma.shape[0]))
    assert est.ready()
    assert not np.allclose(est.value(fallback), 0.05 * fallback)


def test_omega_scales_with_observed_error(toy_market):
    """A cell whose forecasts are worse must end up with a wider Omega."""
    n = 5
    good = OmegaEstimator(k=n, tau=0.05, window=52, minimum=10)
    bad = OmegaEstimator(k=n, tau=0.05, window=52, minimum=10)
    rng = np.random.default_rng(6)
    for _ in range(30):
        good.add(rng.normal(scale=0.005, size=n))
        bad.add(rng.normal(scale=0.020, size=n))
    assert np.all(bad.value(np.ones(n)) > good.value(np.ones(n)))


# ------------------------------------------------- forecast-level inference

def test_clustered_clark_west_is_not_inflated_by_a_correlated_cross_section():
    """The M6 draft's forecast-level inference was wrong; this pins the fix.

    Pooling every asset-date pair and treating them as independent understates
    the standard error whenever the cross-section is correlated.  Here the
    truth is driven by a single common factor, so the Clark-West terms are
    strongly correlated across assets, and the pooled statistic must come out
    materially larger than the date-clustered one.
    """
    from src.evaluation import clark_west

    rng = np.random.default_rng(0)
    n_dates, n_assets = 600, 30
    common = rng.normal(scale=0.02, size=n_dates)          # one shared driver
    truth = common[:, None] + rng.normal(scale=0.004, size=(n_dates, n_assets))
    forecast = 0.05 * truth + rng.normal(scale=0.002, size=truth.shape)

    dates = pd.bdate_range("2010-01-04", periods=n_dates)
    cols = [f"A{i:02d}" for i in range(n_assets)]
    result = clark_west(pd.DataFrame(forecast, dates, cols),
                        pd.DataFrame(truth, dates, cols))

    assert result["n_dates"] == n_dates
    assert result["inflation"] > 2.0, result
    assert abs(result["statistic"]) < abs(result["statistic_pooled_invalid"])


def test_clustered_clark_west_matches_pooled_when_assets_are_independent():
    """With an uncorrelated cross-section there is nothing to correct, so the
    two statistics should agree closely.  This is why the factor targets were
    barely affected: the factor portfolios are orthogonal by construction."""
    from src.evaluation import clark_west

    rng = np.random.default_rng(1)
    n_dates, n_assets = 600, 30
    truth = rng.normal(scale=0.02, size=(n_dates, n_assets))   # no common driver
    forecast = 0.05 * truth + rng.normal(scale=0.002, size=truth.shape)

    dates = pd.bdate_range("2010-01-04", periods=n_dates)
    cols = [f"A{i:02d}" for i in range(n_assets)]
    result = clark_west(pd.DataFrame(forecast, dates, cols),
                        pd.DataFrame(truth, dates, cols))

    assert 0.7 < result["inflation"] < 1.4, result


def test_newey_west_se_exceeds_iid_under_positive_autocorrelation():
    from src.evaluation import newey_west_se

    rng = np.random.default_rng(2)
    n = 800
    series = np.empty(n)
    series[0] = rng.normal()
    for t in range(1, n):                       # AR(1) with rho = 0.7
        series[t] = 0.7 * series[t - 1] + rng.normal()

    iid = series.std(ddof=1) / np.sqrt(n)
    assert newey_west_se(series, lag=8) > iid
