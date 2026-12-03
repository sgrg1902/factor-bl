"""Unit tests for WP1 fixes: bootstrap CI/p consistency, horizon annualisation,
VA-based DSR from trials, circular-shift placebo, and single-spec_id table guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestParams, build_bases, quarter_ends, rebalance_dates, run_cell
from src.data_loader import Panel
from src.evaluation import (bootstrap_delta_ir, deflated_sharpe_from_trials,
                            information_ratio, value_added)
from src.placebo import admissible_shifts, run_single_shift
from src.tables import build_table_from_registry


def test_bootstrap_ci_and_pvalue_agree_exactly_across_simulated_series():
    """WP1.1: p < 0.05 holds iff the 95% percentile CI excludes zero."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2010-01-04", periods=400, freq="W-FRI")
    for mean_diff in (-0.004, -0.001, 0.0, 0.0005, 0.002, 0.005):
        va_a = pd.Series(rng.normal(0.0, 0.01, size=len(dates)), index=dates)
        va_b = pd.Series(va_a.to_numpy() + rng.normal(mean_diff, 0.008, size=len(dates)), index=dates)
        res = bootstrap_delta_ir(va_a, va_b, n_boot=4000, seed=7)
        ci_excludes_zero = (res["ci_low"] > 0.0) or (res["ci_high"] < 0.0)
        assert (res["p_value"] < 0.05) == ci_excludes_zero, (
            f"Disagreement for mean_diff={mean_diff}: CI=[{res['ci_low']:.4f}, {res['ci_high']:.4f}], "
            f"p={res['p_value']:.4f}"
        )
        assert np.isfinite(res["mean_block"]) and res["mean_block"] >= 1.0


def test_bootstrap_annualisation_respects_explicit_horizon_periods():
    """WP1.2: explicit periods=252/h produces exact annualised IR at h=5, 21, 63."""
    rng = np.random.default_rng(9)
    for h in (5, 21, 63):
        periods = 252.0 / h
        n = 500
        # Construct series with known sample mean/sd -> known annualised IR difference
        raw_a = rng.normal(0.0, 1.0, size=n)
        raw_a = (raw_a - raw_a.mean()) / raw_a.std(ddof=1)
        raw_b = raw_a.copy()
        # Target per-period Sharpe: 0.0 for A, 1.0 / sqrt(periods) for B -> dIR = +1.0
        va_a = pd.Series(raw_a * 0.01)
        va_b = pd.Series(raw_b * 0.01 + (0.01 / np.sqrt(periods)))
        res = bootstrap_delta_ir(va_a, va_b, n_boot=500, mean_block=2.0, seed=0, periods=periods)
        assert res["delta_ir"] == pytest.approx(1.0, abs=1e-10)


def test_deflated_sharpe_from_trials_penalises_large_trial_family():
    """WP1.3: DSR on VA series decreases as trial family size grows."""
    rng = np.random.default_rng(4)
    va = pd.Series(rng.normal(0.001, 0.01, size=500))
    small = deflated_sharpe_from_trials(va, [0.5, 0.6], periods=252 / 5)
    large = deflated_sharpe_from_trials(va, list(rng.normal(0.0, 0.6, size=100)), periods=252 / 5)
    assert small["n_trials"] == 2 and large["n_trials"] == 100
    assert large["sr0_threshold"] > small["sr0_threshold"]
    assert large["dsr"] < small["dsr"]


def test_placebo_shift_zero_matches_live_run_exactly():
    """WP1.4: shift=0 must reproduce live run_cell to within 1e-12 and apply same shift to all cells."""
    rng = np.random.default_rng(21)
    n_days, n_assets = 900, 8
    basis, _ = np.linalg.qr(rng.normal(size=(n_assets, 3)))
    loadings = basis * np.array([3.0, 1.5, 1.2])
    loadings[:, 0] = np.abs(loadings[:, 0])
    rets = rng.normal(scale=0.01, size=(n_days, 3)) @ loadings.T + rng.normal(scale=0.004, size=(n_days, n_assets))
    dates = pd.bdate_range("2005-01-03", periods=n_days)
    cols = [f"A{i}" for i in range(n_assets)]
    df = pd.DataFrame(rets, index=dates, columns=cols)
    wts = pd.DataFrame(np.full((n_days, n_assets), 1.0 / n_assets), index=dates, columns=cols)
    panel = Panel(returns=df, excess=df, weights=wts, names=cols)

    retrain = quarter_ends(dates, dates[520], dates[-10])
    bases = build_bases(panel, retrain, k=3, window=504)
    rebs = rebalance_dates(dates, retrain[0] + pd.Timedelta(days=1), dates[-10], 5)
    afc = pd.DataFrame(rng.normal(scale=0.005, size=(len(rebs), n_assets)), index=rebs, columns=cols)
    ffc = pd.DataFrame(rng.normal(scale=0.005, size=(len(rebs), 3)), index=rebs, columns=["F1", "F2", "F3"])

    prm = BacktestParams(
        cov_window=400, factor_window=504, omega_window=20, omega_minimum=8,
        scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25,
    )
    t0, t1 = rebs[0], rebs[-1]

    # Direct live run
    live_a = run_cell("A", panel, bases, afc, None, prm, t0, t1)
    ctrl_a = run_cell("A", panel, bases, afc, None, prm, t0, t1, neutral=True, omega_override=live_a.omega_path)
    live_b = run_cell("B", panel, bases, None, ffc, prm, t0, t1)
    ctrl_b = run_cell("B", panel, bases, None, ffc, prm, t0, t1, neutral=True, omega_override=live_b.omega_path)
    ir_a = information_ratio(value_added(live_a.returns_net, ctrl_a.returns_net))
    ir_b = information_ratio(value_added(live_b.returns_net, ctrl_b.returns_net))

    row0 = run_single_shift(0, panel, bases, afc, ffc, {"A": prm, "B": prm}, t0, t1)
    assert row0["ir_va_A"] == pytest.approx(ir_a, abs=1e-12)
    assert row0["ir_va_B"] == pytest.approx(ir_b, abs=1e-12)
    assert row0["delta_ir_BA"] == pytest.approx(ir_b - ir_a, abs=1e-12)

    shifts = admissible_shifts(len(rebs), horizon=5)
    assert shifts[0] == 26 and shifts[-1] == len(rebs) - 26


def test_table_builder_rejects_mixed_spec_ids():
    """WP1.5: closes S1d by raising ValueError if a table row mixes two spec_ids."""
    reg = pd.DataFrame([
        {"spec_id": "s_k0", "net_sharpe": 0.81, "delta_ir": 0.53},
        {"spec_id": "s_k50", "net_sharpe": 0.86, "delta_ir": 0.33},
    ])
    good = build_table_from_registry(
        reg,
        [{"label": "TS-JEPA", "column_spec_ids": {"net_sharpe": "s_k50", "delta_ir": "s_k50"}}],
        ["net_sharpe", "delta_ir"],
    )
    assert len(good) == 1 and good.iloc[0]["net_sharpe"] == 0.86

    with pytest.raises(ValueError, match="mixes multiple spec_ids"):
        build_table_from_registry(
            reg,
            [{"label": "TS-JEPA-mixed", "column_spec_ids": {"net_sharpe": "s_k50", "delta_ir": "s_k0"}}],
            ["net_sharpe", "delta_ir"],
        )
