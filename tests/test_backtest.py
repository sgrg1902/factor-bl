"""End-to-end smoke test of the backtest on a synthetic market.

Proves the full chain runs and behaves sensibly before any real data is
touched: forecasts -> views -> posterior -> optimiser -> costs -> statistics.
The synthetic market has a planted factor structure and a *deliberately
informative* forecast, so a cell fed the real signal must beat its own
neutral-view control.  If that fails, the plumbing is wrong.

Run with:  python -m pytest tests/ -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import (BacktestParams, build_bases, quarter_ends,
                          rebalance_dates, run_cell)
from src.data_loader import Panel
from src.evaluation import delta_ir, information_ratio, value_added


def synthetic_panel(n_days: int = 2600, n_assets: int = 12, seed: int = 3):
    """A factor market with known structure and a tradable weekly signal."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(n_assets, 3)))
    loadings = basis * np.array([3.0, 1.6, 1.3])
    loadings[:, 0] = np.abs(loadings[:, 0])

    factors = rng.normal(scale=0.01, size=(n_days, 3))
    noise = rng.normal(scale=0.004, size=(n_days, n_assets))
    returns = factors @ loadings.T + noise

    dates = pd.bdate_range("2005-01-03", periods=n_days)
    columns = [f"I{i:02d}" for i in range(n_assets)]
    frame = pd.DataFrame(returns, index=dates, columns=columns)

    weights = pd.DataFrame(np.full((n_days, n_assets), 1.0 / n_assets),
                           index=dates, columns=columns)
    return Panel(returns=frame, excess=frame, weights=weights, names=columns)


def oracle_forecasts(panel: Panel, dates: pd.DatetimeIndex, horizon: int,
                     skill: float, seed: int = 5) -> pd.DataFrame:
    """Forecasts that are the truth plus noise, with ``skill`` in [0, 1].

    ``skill=0`` is pure noise; ``skill=1`` is perfect foresight.  Used to check
    that the pipeline rewards information and only information.
    """
    rng = np.random.default_rng(seed)
    calendar = panel.excess.index
    rows = {}
    for date in dates:
        pos = calendar.get_loc(date)
        future = panel.excess.iloc[pos + 1: pos + 1 + horizon]
        if len(future) < horizon:
            continue
        truth = (1.0 + future).prod().to_numpy() - 1.0
        rows[date] = pd.Series(skill * truth + (1.0 - skill) *
                               rng.normal(scale=truth.std(), size=len(truth)),
                               index=panel.excess.columns)
    return pd.DataFrame(rows).T.sort_index()


@pytest.fixture(scope="module")
def harness():
    panel = synthetic_panel()
    params = BacktestParams(cov_window=504, factor_window=504, omega_minimum=8,
                            omega_window=26)
    calendar = panel.excess.index
    start, end = calendar[800], calendar[-10]

    retrain = quarter_ends(calendar, calendar[600], end)
    bases = build_bases(panel, retrain, k=3, window=params.factor_window)
    rebalances = rebalance_dates(calendar, start, end, params.horizon)
    return panel, params, bases, rebalances, start, end


def test_backtest_runs_and_conserves_the_budget(harness):
    panel, params, bases, rebalances, start, end = harness
    forecasts = oracle_forecasts(panel, rebalances, params.horizon, skill=0.3)

    result = run_cell("A", panel, bases, forecasts, None, params, start, end)

    assert len(result.returns_net) > 100
    assert np.allclose(result.weights.sum(axis=1), 1.0, atol=1e-6)
    assert result.weights.to_numpy().min() >= -1e-8
    assert result.weights.to_numpy().max() <= params.cap + 1e-8
    # Net is gross less cost, exactly.
    assert np.allclose(result.returns_net, result.returns_gross - result.costs)


def test_neutral_control_is_cheaper_and_less_active(harness):
    """The control holds a portfolio driven only by the prior, so it should
    trade less than a cell reacting to weekly views."""
    panel, params, bases, rebalances, start, end = harness
    forecasts = oracle_forecasts(panel, rebalances, params.horizon, skill=0.3)

    live = run_cell("A", panel, bases, forecasts, None, params, start, end)
    control = run_cell("A", panel, bases, forecasts, None, params, start, end,
                       neutral=True, omega_override=live.omega_path)

    assert control.turnover.mean() < live.turnover.mean()
    assert control.costs.sum() < live.costs.sum()


def test_informative_views_beat_their_own_control(harness):
    """The acceptance test for the whole chain.

    With genuinely informative views the cell must add value over its own
    neutral-view control.  With pure noise it must not.
    """
    panel, params, bases, rebalances, start, end = harness

    good = oracle_forecasts(panel, rebalances, params.horizon, skill=0.5, seed=5)
    live = run_cell("A", panel, bases, good, None, params, start, end)
    control = run_cell("A", panel, bases, good, None, params, start, end,
                       neutral=True, omega_override=live.omega_path)
    ir_good = information_ratio(value_added(live.returns_net, control.returns_net))

    noise = oracle_forecasts(panel, rebalances, params.horizon, skill=0.0, seed=9)
    live_n = run_cell("A", panel, bases, noise, None, params, start, end)
    control_n = run_cell("A", panel, bases, noise, None, params, start, end,
                         neutral=True, omega_override=live_n.omega_path)
    ir_noise = information_ratio(value_added(live_n.returns_net, control_n.returns_net))

    assert ir_good > 0.5, f"informative views added nothing: IR={ir_good:.2f}"
    assert ir_good > ir_noise


def test_factor_cell_runs_and_trades_less_than_the_asset_cell(harness):
    """The construction effect the M5 placebo documented, reproduced here.

    For comparable forecast noise, views on three factor portfolios move the
    portfolio less than thirty asset views, which is exactly why the headline
    is scored against each cell's own control rather than on raw Sharpe.
    """
    panel, params, bases, rebalances, start, end = harness
    n_factors = bases[sorted(bases)[0]].k

    asset_noise = oracle_forecasts(panel, rebalances, params.horizon, skill=0.0, seed=12)
    factor_noise = pd.DataFrame(
        np.random.default_rng(13).normal(scale=asset_noise.to_numpy().std(),
                                         size=(len(asset_noise), n_factors)),
        index=asset_noise.index, columns=[f"F{i + 1}" for i in range(n_factors)])

    cell_a = run_cell("A", panel, bases, asset_noise, None, params, start, end)
    cell_b = run_cell("B", panel, bases, None, factor_noise, params, start, end)

    assert len(cell_b.returns_net) > 100
    assert cell_b.turnover.mean() < cell_a.turnover.mean()


def test_placebo_shift_destroys_value_added(harness):
    """A time-shifted copy of an informative forecast must stop adding value."""
    panel, params, bases, rebalances, start, end = harness
    good = oracle_forecasts(panel, rebalances, params.horizon, skill=0.5, seed=5)

    live = run_cell("A", panel, bases, good, None, params, start, end)
    control = run_cell("A", panel, bases, good, None, params, start, end,
                       neutral=True, omega_override=live.omega_path)
    ir_real = information_ratio(value_added(live.returns_net, control.returns_net))

    dates = list(good.index)
    shift = 60
    shift_map = {d: dates[(i + shift) % len(dates)] for i, d in enumerate(dates)}
    placebo = run_cell("A", panel, bases, good, None, params, start, end,
                       shift_map=shift_map, omega_override=live.omega_path)
    ir_placebo = information_ratio(value_added(placebo.returns_net, control.returns_net))

    assert ir_real > ir_placebo


def test_cells_sharing_a_forecaster_are_not_identical(harness):
    """A and C consume the same forecasts but differ in structure, so their
    results must differ -- otherwise the 2x2 design is not doing anything."""
    panel, params, bases, rebalances, start, end = harness
    forecasts = oracle_forecasts(panel, rebalances, params.horizon, skill=0.4)

    a = run_cell("A", panel, bases, forecasts, None, params, start, end)
    c = run_cell("C", panel, bases, forecasts, None, params, start, end)

    common = a.returns_net.index.intersection(c.returns_net.index)
    assert len(common) > 100
    assert not np.allclose(a.returns_net.loc[common], c.returns_net.loc[common])
