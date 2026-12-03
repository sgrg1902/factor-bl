"""Unit tests for Phase 0 bug fixes, Phase 1 transmission repairs, Phase 2
modern forecasters, Phase 3 economic factors, and Track 2 calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ablations import cross_map
from src.backtest import BacktestParams, build_bases, quarter_ends, rebalance_dates, run_cell
from src.black_litterman import equilibrium_prior, optimise, posterior
from src.data_loader import Panel
from src.factors import EconomicFactorEstimator, FactorEstimator, drop_market_factor
from src.features import build_sequences
from src.forecaster import TrainConfig, build_forecaster
from src.modern_forecasters import (ChronosOptInGuard, calibration_metrics,
                                    pretrain_ts_jepa)
from src.views import OmegaEstimator, prior_view_variance


@pytest.fixture
def synth_market():
    rng = np.random.default_rng(17)
    n_days, n_assets = 1200, 10
    basis, _ = np.linalg.qr(rng.normal(size=(n_assets, 3)))
    loadings = basis * np.array([3.0, 1.5, 1.2])
    loadings[:, 0] = np.abs(loadings[:, 0])
    factors = rng.normal(scale=0.01, size=(n_days, 3))
    returns = factors @ loadings.T + rng.normal(scale=0.004, size=(n_days, n_assets))
    dates = pd.bdate_range("2005-01-03", periods=n_days)
    cols = [f"A{i:02d}" for i in range(n_assets)]
    frame = pd.DataFrame(returns, index=dates, columns=cols)
    weights = pd.DataFrame(np.full((n_days, n_assets), 1.0 / n_assets),
                           index=dates, columns=cols)
    return Panel(returns=frame, excess=frame, weights=weights, names=cols)


def test_phase0_ablations_cross_map_uses_active_quarterly_basis(synth_market):
    """Phase 0 fix: cross_map must use the active basis per date, not a frozen first basis."""
    cal = synth_market.excess.index
    retrain = quarter_ends(cal, cal[550], cal[-10])
    bases = build_bases(synth_market, retrain, k=3, window=504)
    eval_dates = cal[600::20][:10]
    rng = np.random.default_rng(2)
    a_fc = pd.DataFrame(rng.normal(scale=0.01, size=(len(eval_dates), synth_market.n_assets)),
                        index=eval_dates, columns=synth_market.names)
    f_fc = pd.DataFrame(rng.normal(scale=0.01, size=(len(eval_dates), 3)),
                        index=eval_dates, columns=["F1", "F2", "F3"])

    c_fc, d_fc = cross_map(a_fc, f_fc, bases, synth_market.names, k=3)
    # Last date must match the latest active basis, not the earliest basis
    last_dt = eval_dates[-1]
    active_b = bases[max(d for d in bases if d <= last_dt)]
    assert np.allclose(c_fc.loc[last_dt].to_numpy(), active_b.loadings @ a_fc.loc[last_dt].to_numpy())
    assert np.allclose(d_fc.loc[last_dt].to_numpy(), active_b.pseudo_inverse() @ f_fc.loc[last_dt].to_numpy())


def test_phase1_removing_tau_cancellation_reduces_effective_dof(synth_market):
    """Phase 1 Fix A: scale_by_tau=False restores Bayesian shrinkage via tau=0.05."""
    sigma = np.cov(synth_market.excess.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    pi = equilibrium_prior(sigma, np.full(n, 1.0 / n), lam=2.5)
    p = np.eye(n)
    fb = prior_view_variance(p, sigma)

    om_m7 = OmegaEstimator(n, tau=0.05, scale_by_tau=True).value(fb)
    om_fixed = OmegaEstimator(n, tau=0.05, scale_by_tau=False).value(fb)
    dof_m7 = posterior(pi, sigma, 0.05, p, pi + 0.01, om_m7).effective_dof
    dof_fixed = posterior(pi, sigma, 0.05, p, pi + 0.01, om_fixed).effective_dof
    assert dof_fixed < 0.25 * dof_m7


def test_phase1_drop_market_factor_is_strictly_dollar_neutral(synth_market):
    """Phase 1 Fix C: F2..FK must be strictly dollar-neutral with unit L1 gross exposure."""
    est = FactorEstimator(k=3, window=504)
    basis = est.estimate(synth_market.excess, synth_market.excess.index[-1])
    dn = drop_market_factor(basis)
    assert dn.k == 2
    assert np.allclose(dn.row_exposures(), 0.0, atol=1e-10)
    assert np.allclose(np.abs(dn.loadings).sum(axis=1), 1.0, atol=1e-10)


def test_phase1_l1_cost_hurdle_reduces_turnover(synth_market):
    """Phase 1 Fix D: L1 turnover penalty in optimise() must reduce rebalancing trade size."""
    sigma = np.cov(synth_market.excess.to_numpy(), rowvar=False)
    n = sigma.shape[0]
    w_prev = np.full(n, 1.0 / n)
    mu = equilibrium_prior(sigma, w_prev, lam=2.5) + np.linspace(-0.001, 0.001, n)

    w_free = optimise(mu, sigma, lam=2.5, cap=0.25, long_only=True, w_prev=w_prev, tc_penalty=0.0)
    w_tc = optimise(mu, sigma, lam=2.5, cap=0.25, long_only=True, w_prev=w_prev, tc_penalty=0.002)
    assert np.abs(w_tc - w_prev).sum() < np.abs(w_free - w_prev).sum()
    assert abs(w_tc.sum() - 1.0) < 1e-6


def test_phase2_modern_forecasters_fit_and_predict_cleanly(synth_market, tmp_path: Path):
    """All new Phase 2 forecasters fit on embargoed splits and return finite arrays."""
    data = build_sequences(synth_market.excess.iloc[:400], synth_market.excess.iloc[:400, :3],
                           lookback=60, horizon=5)
    cfg = TrainConfig(max_epochs=3, seeds=(0,), batch_size=64)

    for name in ("patch_itransformer", "sys1_dist", "df_bl"):
        m = build_forecaster(name, cfg, n_outputs=3)
        m.fit(data)
        preds = m.predict(data.x[:8])
        assert preds.shape == (8, 3)
        assert np.all(np.isfinite(preds))
        if name == "sys1_dist":
            mean, var = m.predict_with_variance(data.x[:8])
            assert var.shape == (8, 3) and np.all(var > 0)

    # TS-JEPA pretraining enforces strict < 2000-01-01 cutoff
    with pytest.raises(AssertionError):
        pretrain_ts_jepa(synth_market.excess, tmp_path / "bad.pt", epochs=1)

    pre_dates = pd.bdate_range("1995-01-03", periods=400)
    pre_df = pd.DataFrame(synth_market.excess.iloc[:400].to_numpy(),
                          index=pre_dates, columns=synth_market.names)
    ckpt = tmp_path / "jepa_ok.pt"
    pretrain_ts_jepa(pre_df, ckpt, lookback=60, horizon=5, d_embed=8, epochs=2)
    jm = build_forecaster("ts_jepa", cfg, n_outputs=3, checkpoint_path=ckpt)
    jm.fit(data)
    jpred = jm.predict(data.x[:8])
    assert jpred.shape == (8, 3) and np.all(np.isfinite(jpred))


def test_phase3_economic_factor_estimator_is_dollar_neutral_and_unit_l1(synth_market):
    rng = np.random.default_rng(9)
    econ = pd.DataFrame(rng.normal(scale=0.008, size=(len(synth_market.excess), 4)),
                        index=synth_market.excess.index,
                        columns=["SMB", "HML", "RMW", "CMA"])
    est = EconomicFactorEstimator(econ, window=504)
    basis = est.estimate(synth_market.excess, synth_market.excess.index[-1])
    assert basis.loadings.shape == (4, synth_market.n_assets)
    assert np.allclose(basis.row_exposures(), 0.0, atol=1e-10)
    assert np.allclose(np.abs(basis.loadings).sum(axis=1), 1.0, atol=1e-10)


def test_track2_calibration_metrics_and_chronos_guard():
    rng = np.random.default_rng(1)
    y = rng.normal(scale=0.02, size=(100, 3))
    edges = np.quantile(y, np.linspace(0, 1, 8), axis=0)
    probs = np.full((100, 3, 7), 1.0 / 7.0)
    m = calibration_metrics(probs, y, edges)
    assert 0.0 <= m["ece"] <= 1.0
    assert 0.0 <= m["brier"] <= 2.0

    with pytest.raises(RuntimeError):
        ChronosOptInGuard(allow_download=False)
