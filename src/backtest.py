"""Walk-forward engine: forecast generation and portfolio simulation.

The loop is deliberately split in two.

``generate_forecasts`` trains a model from scratch at each quarter end and
produces one forecast per weekly rebalance date in the quarter that follows.
It is the expensive half, and its output is cached, because the *asset*
forecast feeds both cell A and cell C and the *factor* forecast feeds both
cell B and cell D.  Training once per target rather than once per cell is what
makes the 2x2 design affordable, and it also guarantees that cells sharing a
forecaster really do share identical numbers.

``run_cell`` is the cheap half: given cached forecasts it builds ``P`` and
``Q``, updates ``Omega`` from matured errors, solves the optimiser and accrues
returns net of costs.  Running a cell and its neutral control through the same
function with the same inputs is what makes the control a true like-for-like.

Point-in-time discipline, asserted in the tests rather than assumed:
every quantity used at date ``t`` is computed from data indexed at or before
``t``, and every target spans ``t+1`` onward.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .black_litterman import (ewma_covariance, equilibrium_prior, neutral_views,
                              optimise, posterior)
from .data_loader import Panel
from .factors import FactorBasis, FactorEstimator
from .features import build_sequences, forward_returns
from .forecaster import TrainConfig, build_forecaster
from .views import CELL_SPEC, OmegaEstimator, build_p, build_q, prior_view_variance


@dataclass
class BacktestParams:
    """Frozen before the evaluation sample is opened."""

    horizon: int = 5                 # trading days held per rebalance
    lookback: int = 60               # input window
    lam: float = 2.5                 # risk aversion
    tau: float = 0.05                # prior scale
    cov_span: int = 180              # EWMA span in days
    cov_window: int = 756            # trailing days used for the covariance
    factor_window: int = 504         # trailing days used for the factor basis
    cap: float = 0.25                # per-asset weight cap
    long_only: bool = True
    cost_bp: float = 10.0            # one-way cost in basis points
    omega_window: int = 52
    omega_minimum: int = 26
    implementation_lag: int = 0      # days between view date and trade


def rebalance_dates(calendar: pd.DatetimeIndex, start: pd.Timestamp,
                    end: pd.Timestamp, step: int) -> pd.DatetimeIndex:
    """Every ``step``-th trading day, anchored at the first date >= ``start``."""
    positions = np.where((calendar >= start) & (calendar <= end))[0]
    if len(positions) == 0:
        return pd.DatetimeIndex([])
    return calendar[positions[0]::step]


def quarter_ends(calendar: pd.DatetimeIndex, start: pd.Timestamp,
                 end: pd.Timestamp) -> pd.DatetimeIndex:
    """Last trading day of each calendar quarter in the range."""
    frame = pd.Series(calendar, index=calendar)
    chosen = frame.groupby(calendar.to_period("Q")).last()
    chosen = chosen[(chosen >= start) & (chosen <= end)]
    return pd.DatetimeIndex(chosen.values)


def build_bases(panel: Panel, retrain_dates: pd.DatetimeIndex,
                k: int, window: int) -> dict[pd.Timestamp, FactorBasis]:
    """One aligned factor basis per retraining date."""
    estimator = FactorEstimator(k=k, window=window)
    return {date: estimator.estimate(panel.excess, date) for date in retrain_dates}


def generate_forecasts(panel: Panel,
                       bases: dict[pd.Timestamp, FactorBasis],
                       model_name: str,
                       target: str,
                       params: BacktestParams,
                       config: TrainConfig,
                       rebalances: pd.DatetimeIndex,
                       train_years: int = 10,
                       progress: bool = True) -> dict[str, pd.DataFrame]:
    """Train quarterly and forecast weekly, walk-forward.

    ``target`` is ``"asset"`` or ``"factor"``.  Returns the forecasts and the
    realised targets on the same index, so errors can be formed downstream
    without re-deriving anything.
    """
    calendar = panel.excess.index
    retrain_dates = sorted(bases)
    forecasts, realised, meta = {}, {}, []

    for i, train_date in enumerate(retrain_dates):
        basis = bases[train_date]

        # Rebalances this model is responsible for: after this quarter end and
        # up to (not including) the next one.
        upper = retrain_dates[i + 1] if i + 1 < len(retrain_dates) else calendar[-1]
        due = rebalances[(rebalances > train_date) & (rebalances <= upper)]
        if len(due) == 0:
            continue

        # Training block: a rolling window of history ending at the train date.
        history = panel.excess.loc[:train_date]
        block = history.tail(train_years * 252)
        if len(block) < 3 * 252:
            continue

        if target == "asset":
            target_frame = block
        else:
            # Targets are this quarter's factor portfolios, applied to the
            # whole training block, so the network learns the series it will
            # actually be asked to forecast.
            target_frame = basis.returns(block)

        data = build_sequences(block, target_frame, params.lookback, params.horizon)
        if len(data) < 200:
            continue

        model = build_forecaster(model_name, config, target_frame.shape[1])
        model.fit(data)

        # Forecast at each due rebalance, using only data up to that date.
        rows, truth_rows, dates = [], [], []
        for date in due:
            window = panel.excess.loc[:date].tail(params.lookback)
            if len(window) < params.lookback:
                continue
            x = window.to_numpy(dtype=np.float32)[None, :, :]
            rows.append(model.predict(x)[0])
            dates.append(date)

            # Realised target over the next `horizon` days, for error tracking.
            pos = calendar.get_loc(date)
            if pos + params.horizon < len(calendar):
                future = panel.excess.iloc[pos + 1: pos + 1 + params.horizon]
                if target == "asset":
                    truth_rows.append((1.0 + future).prod().to_numpy() - 1.0)
                else:
                    fut = basis.returns(future)
                    truth_rows.append((1.0 + fut).prod().to_numpy() - 1.0)
            else:
                width = len(rows[-1])
                truth_rows.append(np.full(width, np.nan))

        if not dates:
            continue

        columns = ([f"F{j + 1}" for j in range(basis.k)] if target == "factor"
                   else list(panel.excess.columns))
        for date, row, truth in zip(dates, rows, truth_rows):
            forecasts[date] = pd.Series(row, index=columns)
            realised[date] = pd.Series(truth, index=columns)

        meta.append({"train_date": train_date, "n_train": len(data),
                     "n_forecasts": len(dates),
                     "val_loss": getattr(model, "validation_loss", lambda: np.nan)()
                     if hasattr(model, "validation_loss") else np.nan,
                     "alpha": getattr(model, "alpha_", np.nan)})
        if progress:
            print(f"  {model_name}/{target} {train_date.date()} "
                  f"train={len(data)} fc={len(dates)}", flush=True)

    return {
        "forecast": pd.DataFrame(forecasts).T.sort_index(),
        "realised": pd.DataFrame(realised).T.sort_index(),
        "meta": pd.DataFrame(meta),
    }


def _basis_for(date: pd.Timestamp, bases: dict[pd.Timestamp, FactorBasis]) -> FactorBasis:
    """The basis in force at ``date``: the most recent one estimated at or before it."""
    keys = [d for d in sorted(bases) if d <= date]
    if not keys:
        raise KeyError(f"No factor basis available at {date}")
    return bases[keys[-1]]


@dataclass
class CellResult:
    returns_net: pd.Series
    returns_gross: pd.Series
    costs: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    diagnostics: pd.DataFrame
    omega_path: dict = field(default_factory=dict)


def run_cell(cell: str,
             panel: Panel,
             bases: dict[pd.Timestamp, FactorBasis],
             asset_forecasts: pd.DataFrame | None,
             factor_forecasts: pd.DataFrame | None,
             params: BacktestParams,
             start: pd.Timestamp,
             end: pd.Timestamp,
             neutral: bool = False,
             shift_map: dict[pd.Timestamp, pd.Timestamp] | None = None,
             omega_override: dict | None = None) -> CellResult:
    """Simulate one cell (or its neutral-view control) over ``start``..``end``.

    ``neutral`` replaces the views with ``Q = P Pi`` while leaving ``P``,
    ``Omega``, the optimiser and the cost model untouched.

    ``shift_map`` implements the time-shift placebo: the *view surprise*
    ``Q - P Pi`` at date ``t`` is taken from the mapped date instead, keeping
    the current ``Omega`` and the current prior.  This destroys the timing
    relationship between forecast and subsequent return while preserving the
    dispersion, persistence and cross-sectional shape of the forecasts.

    ``omega_override`` supplies a pre-recorded ``Omega`` path.  The control and
    the placebo runs of a cell are given the *live* cell's path, so that the
    only thing that differs between a cell and its control is the content of
    the views.  Without this the control would estimate ``Omega`` from its own
    (information-free) errors and would no longer be like-for-like, which the
    M5 peer review correctly identified as a hole in the protocol.
    """
    spec = CELL_SPEC[cell]
    calendar = panel.excess.index
    n_assets = panel.n_assets

    source = asset_forecasts if spec["target"] == "asset" else factor_forecasts
    if source is None:
        raise ValueError(f"Cell {cell} needs {spec['target']} forecasts")

    dates = source.index[(source.index >= start) & (source.index <= end)]
    k_views = (bases[sorted(bases)[0]].k if spec["structure"] == "factor" else n_assets)
    omega_est = OmegaEstimator(k_views, params.tau,
                               params.omega_window, params.omega_minimum)

    pending: list[tuple[pd.Timestamp, np.ndarray, FactorBasis]] = []
    current_basis: FactorBasis | None = None

    w_prev = panel.weights.loc[dates[0]].to_numpy()
    rows, weight_rows, diag_rows, omega_path = [], {}, [], {}
    cost_rate = params.cost_bp / 1e4

    for date in dates:
        basis = _basis_for(date, bases)
        if spec["structure"] == "factor" and (current_basis is None
                                              or basis.date != current_basis.date):
            omega_est.rebase(basis)
        current_basis = basis

        # ---- prior -------------------------------------------------------
        block = panel.excess.loc[:date].tail(params.cov_window).to_numpy()
        sigma = ewma_covariance(block, params.cov_span, params.horizon)
        w_mkt = panel.weights.loc[date].to_numpy()
        pi = equilibrium_prior(sigma, w_mkt, params.lam)

        # ---- views -------------------------------------------------------
        p = build_p(spec["structure"], basis, n_assets)
        q_neutral = neutral_views(p, pi)

        if neutral:
            q = q_neutral
        else:
            view_date = date if shift_map is None else shift_map.get(date, date)
            if view_date not in source.index:
                view_date = date
            raw = source.loc[view_date].to_numpy()
            if spec["target"] == "asset":
                q_raw = build_q(cell, raw, None, basis)
            else:
                q_raw = build_q(cell, None, raw, basis)
            if shift_map is None:
                q = q_raw
            else:
                # Keep today's prior, borrow the surprise from the shifted date.
                donor_basis = _basis_for(view_date, bases)
                p_donor = build_p(spec["structure"], donor_basis, n_assets)
                block_d = panel.excess.loc[:view_date].tail(params.cov_window).to_numpy()
                sigma_d = ewma_covariance(block_d, params.cov_span, params.horizon)
                pi_d = equilibrium_prior(sigma_d, panel.weights.loc[view_date].to_numpy(),
                                         params.lam)
                q = q_neutral + (q_raw - neutral_views(p_donor, pi_d))

        if omega_override is not None and date in omega_override:
            omega = np.asarray(omega_override[date], dtype=float)
        else:
            omega = omega_est.value(prior_view_variance(p, sigma))
        omega_path[date] = omega.copy()

        # ---- posterior and weights ---------------------------------------
        result = posterior(pi, sigma, params.tau, p, q, omega)
        w_target = optimise(result.mu, result.sigma_bl, params.lam,
                            cap=params.cap, long_only=params.long_only,
                            w_prev=w_prev)

        # ---- trade, hold, accrue ------------------------------------------
        turnover = float(np.abs(w_target - w_prev).sum())
        cost = cost_rate * turnover

        pos = calendar.get_loc(date)
        future = panel.returns.iloc[pos + 1: pos + 1 + params.horizon]
        if len(future) < params.horizon:
            break
        growth = (1.0 + future).prod().to_numpy()
        gross = float(w_target @ growth - 1.0)

        rows.append({"date": date, "gross": gross, "net": gross - cost,
                     "cost": cost, "turnover": turnover})
        weight_rows[date] = pd.Series(w_target, index=panel.excess.columns)
        diag_rows.append({"date": date, "effective_dof": result.effective_dof,
                          "active_share": float(np.abs(w_target - w_mkt).sum() / 2),
                          "omega_mean": float(np.mean(omega))})

        # Weights drift with returns until the next rebalance.
        drifted = w_target * growth
        w_prev = drifted / drifted.sum()

        # ---- mature forecast errors into Omega ----------------------------
        # A view stated at d0 for d0+1..d0+horizon can only be scored once
        # those days have happened, so it enters Omega at d0+horizon and not
        # before.  The error is the view minus what the view portfolio, in the
        # basis that was in force when the view was made, actually returned.
        pending.append((date, np.asarray(q, dtype=float), basis))
        still_pending = []
        for d0, q0, basis0 in pending:
            pos0 = calendar.get_loc(d0)
            if pos0 + params.horizon > pos:
                still_pending.append((d0, q0, basis0))
                continue
            future0 = panel.excess.iloc[pos0 + 1: pos0 + 1 + params.horizon]
            if spec["structure"] == "factor":
                truth = (1.0 + basis0.returns(future0)).prod().to_numpy() - 1.0
            else:
                truth = (1.0 + future0).prod().to_numpy() - 1.0
            omega_est.add(q0 - truth)
        pending = still_pending

    frame = pd.DataFrame(rows).set_index("date")
    return CellResult(
        returns_net=frame["net"],
        returns_gross=frame["gross"],
        costs=frame["cost"],
        turnover=frame["turnover"],
        weights=pd.DataFrame(weight_rows).T,
        diagnostics=pd.DataFrame(diag_rows).set_index("date"),
        omega_path=omega_path,
    )
