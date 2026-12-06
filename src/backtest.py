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

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .black_litterman import (ewma_covariance, equilibrium_prior, neutral_views,
                              optimise, posterior)
from .data_loader import Panel
from .factors import (EconomicFactorEstimator, FactorBasis, FactorEstimator,
                      drop_market_factor)
from .features import build_sequences, forward_returns
from .forecaster import TrainConfig, build_forecaster
from .sample_lock import assert_window_unlocked
from .views import CELL_SPEC, OmegaEstimator, build_p, build_q, prior_view_variance


@dataclass
class BacktestParams:
    """Backtest configuration for Black-Litterman portfolio simulation.

    Default values reproduce the pre-registered M7 design freeze
    (``config/design_freeze.yaml``, frozen 2026-10-30 on 2000-2009).
    The trailing flags (``scale_omega_by_tau``, ``center_on_pi``, ``drop_f1``,
    ``tc_hurdle_mult``, ``slope_shrink``, ``omega_scale``) were introduced
    exploratorily in V2 and must be loaded from ``config/v3_freeze.yaml`` for
    confirmatory V3 runs.
    """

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
    scale_omega_by_tau: bool = True  # False fixes M7 tau-cancellation bug
    center_on_pi: bool = False       # True anchors views as P*Pi + demeaned signal
    drop_f1: bool = False            # True drops F1 market mode & dollar-neutralises
    tc_hurdle_mult: float = 0.0      # L1 turnover penalty multiplier on cost_rate
    slope_shrink: bool = False       # True shrinks active signal by causal OLS slope
    omega_scale: float = 1.0         # Optional scalar multiplier on Omega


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
    """One aligned statistical factor basis per retraining date."""
    estimator = FactorEstimator(k=k, window=window)
    return {date: estimator.estimate(panel.excess, date) for date in retrain_dates}


def build_economic_bases(panel: Panel, econ_factors: pd.DataFrame,
                         retrain_dates: pd.DatetimeIndex,
                         window: int) -> dict[pd.Timestamp, FactorBasis]:
    """One point-in-time dollar-neutral economic mimicking basis per quarter."""
    estimator = EconomicFactorEstimator(econ_factors=econ_factors, window=window)
    return {date: estimator.estimate(panel.excess, date) for date in retrain_dates}


def generate_forecasts(panel: Panel,
                       bases: dict[pd.Timestamp, FactorBasis],
                       model_name: str,
                       target: str,
                       params: BacktestParams,
                       config: TrainConfig,
                       rebalances: pd.DatetimeIndex,
                       train_years: int = 10,
                       train_days: int | None = None,
                       progress: bool = True,
                       forecaster_kwargs: dict | None = None) -> dict[str, pd.DataFrame]:
    """Train quarterly and forecast on each rebalance date, walk-forward.

    ``target`` is ``"asset"`` or ``"factor"``.  When ``train_days`` is given
    (e.g. ``2268`` = fixed 9-year rolling window for V3), every quarterly refit
    uses that exact trailing day count so all sample windows share identical
    training history length.
    """
    calendar = panel.excess.index
    retrain_dates = sorted(bases)
    forecasts, variances, realised, meta = {}, {}, {}, []
    f_kwargs = forecaster_kwargs or {}
    window_len = int(train_days) if train_days is not None else int(train_years * 252)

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
        block = history.tail(window_len)
        if len(block) < 3 * 252:
            continue

        if target == "asset":
            target_frame = block
        else:
            target_frame = basis.returns(block)

        data = build_sequences(block, target_frame, params.lookback, params.horizon)
        if len(data) < 200:
            continue

        model = build_forecaster(model_name, config, target_frame.shape[1], **f_kwargs)
        model.fit(data)

        # Forecast at each due rebalance, using only data up to that date.
        has_var = hasattr(model, "predict_with_variance")
        rows, var_rows, truth_rows, dates = [], [], [], []
        for date in due:
            window = panel.excess.loc[:date].tail(params.lookback)
            if len(window) < params.lookback:
                continue
            x = window.to_numpy(dtype=np.float32)[None, :, :]
            if has_var:
                mean, var = model.predict_with_variance(x)
                rows.append(mean[0])
                var_rows.append(var[0])
            else:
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
        for idx_d, (date, row, truth) in enumerate(zip(dates, rows, truth_rows)):
            forecasts[date] = pd.Series(row, index=columns)
            realised[date] = pd.Series(truth, index=columns)
            if has_var:
                variances[date] = pd.Series(var_rows[idx_d], index=columns)

        meta.append({"train_date": train_date, "n_train": len(data),
                     "n_forecasts": len(dates),
                     "val_loss": getattr(model, "validation_loss", lambda: np.nan)()
                     if hasattr(model, "validation_loss") else np.nan,
                     "alpha": getattr(model, "alpha_", np.nan)})
        if progress:
            print(f"  {model_name}/{target} {train_date.date()} "
                  f"train={len(data)} fc={len(dates)}", flush=True)

    out = {
        "forecast": pd.DataFrame(forecasts).T.sort_index(),
        "realised": pd.DataFrame(realised).T.sort_index(),
        "meta": pd.DataFrame(meta),
    }
    if variances:
        out["variance"] = pd.DataFrame(variances).T.sort_index()
    return out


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
             omega_override: dict | None = None,
             native_omega_asset: pd.DataFrame | None = None,
             native_omega_factor: pd.DataFrame | None = None) -> CellResult:
    """Simulate one cell (or its neutral-view control) over ``start``..``end``.

    ``neutral`` replaces the views with ``Q = P Pi`` while leaving ``P``,
    ``Omega``, the optimiser (including any L1 turnover hurdle) and costs
    untouched.  ``native_omega_asset`` / ``native_omega_factor`` optionally
    supply per-date view variances directly from distributional/System-One models.
    """
    assert_window_unlocked(start, end, panel_names=panel.names)
    spec = CELL_SPEC[cell]
    calendar = panel.excess.index
    n_assets = panel.n_assets

    active_bases = (
        {d: drop_market_factor(b) for d, b in bases.items()}
        if params.drop_f1 else bases
    )

    if spec["target"] == "asset":
        source = asset_forecasts
        native_om_src = native_omega_asset
    else:
        if factor_forecasts is None:
            source = None
        else:
            source = factor_forecasts.iloc[:, 1:] if params.drop_f1 else factor_forecasts
        if native_omega_factor is None:
            native_om_src = None
        else:
            native_om_src = native_omega_factor.iloc[:, 1:] if params.drop_f1 else native_omega_factor

    if source is None:
        raise ValueError(f"Cell {cell} needs {spec['target']} forecasts")

    dates = source.index[(source.index >= start) & (source.index <= end)]
    k_views = (active_bases[sorted(active_bases)[0]].k if spec["structure"] == "factor" else n_assets)
    omega_est = OmegaEstimator(
        k_views, params.tau, params.omega_window, params.omega_minimum,
        scale_by_tau=params.scale_omega_by_tau, omega_scale=params.omega_scale,
    )

    q_hist: deque[np.ndarray] = deque(maxlen=104)
    pair_hist: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=104)
    pending: list[tuple[pd.Timestamp, np.ndarray, np.ndarray, FactorBasis]] = []
    current_basis: FactorBasis | None = None

    w_prev = panel.weights.loc[dates[0]].to_numpy()
    rows, weight_rows, diag_rows, omega_path = [], {}, [], {}
    cost_rate = params.cost_bp / 1e4
    tc_pen = params.tc_hurdle_mult * cost_rate

    for date in dates:
        basis = _basis_for(date, active_bases)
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

        view_date = date if shift_map is None else shift_map.get(date, date)
        if view_date not in source.index:
            view_date = date
        raw = source.loc[view_date].to_numpy(dtype=float)
        if spec["target"] == "asset":
            q_raw = build_q(cell, raw, None, basis)
        else:
            q_raw = build_q(cell, None, raw, basis)

        if neutral:
            q = q_neutral
        elif shift_map is not None:
            if params.center_on_pi:
                q_mean = np.mean(np.vstack(q_hist), axis=0) if len(q_hist) >= 12 else np.zeros_like(q_raw)
                active_signal = q_raw - q_mean
                if params.slope_shrink and len(pair_hist) >= 26:
                    qf = np.vstack([a for a, _ in pair_hist]).ravel()
                    yf = np.vstack([b for _, b in pair_hist]).ravel()
                    var_q = float(np.var(qf))
                    slope = float(np.clip(np.cov(qf, yf, ddof=0)[0, 1] / var_q, 0.0, 1.0)) if var_q > 1e-14 else 0.0
                    active_signal = slope * active_signal
                q = q_neutral + active_signal
            else:
                donor_basis = _basis_for(view_date, active_bases)
                p_donor = build_p(spec["structure"], donor_basis, n_assets)
                block_d = panel.excess.loc[:view_date].tail(params.cov_window).to_numpy()
                sigma_d = ewma_covariance(block_d, params.cov_span, params.horizon)
                pi_d = equilibrium_prior(sigma_d, panel.weights.loc[view_date].to_numpy(),
                                         params.lam)
                q = q_neutral + (q_raw - neutral_views(p_donor, pi_d))
        elif params.center_on_pi:
            q_mean = np.mean(np.vstack(q_hist), axis=0) if len(q_hist) >= 12 else np.zeros_like(q_raw)
            active_signal = q_raw - q_mean
            if params.slope_shrink and len(pair_hist) >= 26:
                qf = np.vstack([a for a, _ in pair_hist]).ravel()
                yf = np.vstack([b for _, b in pair_hist]).ravel()
                var_q = float(np.var(qf))
                if var_q > 1e-14:
                    slope = float(np.clip(np.cov(qf, yf, ddof=0)[0, 1] / var_q, 0.0, 1.0))
                else:
                    slope = 0.0
                active_signal = slope * active_signal
            q = q_neutral + active_signal
        else:
            q = q_raw

        if omega_override is not None and date in omega_override:
            omega = np.asarray(omega_override[date], dtype=float)
        elif native_om_src is not None and date in native_om_src.index:
            om_raw = native_om_src.loc[date].to_numpy(dtype=float)
            if cell in ("A", "B"):
                omega = np.maximum(params.omega_scale * om_raw, 1e-10)
            elif cell == "C":
                omega = np.maximum(params.omega_scale * np.einsum("kn,n,kn->k", p, om_raw, p), 1e-10)
            else:
                pinv = basis.pseudo_inverse()
                omega = np.maximum(params.omega_scale * np.einsum("nk,k,nk->n", pinv, om_raw, pinv), 1e-10)
        else:
            omega = omega_est.value(prior_view_variance(p, sigma))
        omega_path[date] = omega.copy()

        # ---- posterior and weights ---------------------------------------
        result = posterior(pi, sigma, params.tau, p, q, omega)
        w_target = optimise(result.mu, result.sigma_bl, params.lam,
                            cap=params.cap, long_only=params.long_only,
                            w_prev=w_prev, tc_penalty=tc_pen)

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
        q_hist.append(q_raw.copy())
        pending.append((date, np.asarray(q, dtype=float), np.asarray(q_raw, dtype=float), basis))
        still_pending = []
        for d0, q0, qraw0, basis0 in pending:
            pos0 = calendar.get_loc(d0)
            if pos0 + params.horizon > pos:
                still_pending.append((d0, q0, qraw0, basis0))
                continue
            future0 = panel.excess.iloc[pos0 + 1: pos0 + 1 + params.horizon]
            if spec["structure"] == "factor":
                truth = (1.0 + basis0.returns(future0)).prod().to_numpy() - 1.0
            else:
                truth = (1.0 + future0).prod().to_numpy() - 1.0
            omega_est.add(q0 - truth)
            pair_hist.append((qraw0, truth))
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
