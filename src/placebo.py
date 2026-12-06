"""Zero-skill circular time-shift placebo engine (WP1.4).

Applies the exact same circular shift ``s`` to both the asset and factor
forecast frames (and any native-Omega variance frames), then reruns the full
pipeline downstream -- including Omega estimation, centring on P Pi, causal
slope shrinkage, L1 cost hurdle, and each cell's own neutral-view control --
so the placebo tests the exact specification being claimed.

Minimum admissible shifts match V3_REVISION_PLAN.md WP1.4:
  * Weekly  (h = 5)  : min_shift = 26 periods
  * Monthly (h = 21) : min_shift = 6 periods
  * Quarterly (h = 63): min_shift = 2 periods
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import BacktestParams, run_cell
from .data_loader import Panel
from .evaluation import information_ratio, value_added
from .factors import FactorBasis
from .views import CELL_SPEC


def min_shift_for_horizon(horizon: int) -> int:
    """Minimum circular shift so shifted forecasts lose timing alignment."""
    if horizon <= 5:
        return 26
    if horizon <= 21:
        return 6
    return 2


def admissible_shifts(n_obs: int, horizon: int, step: int = 1) -> list[int]:
    """All admissible circular shifts ``s in [min_shift, n_obs - min_shift]``."""
    ms = min_shift_for_horizon(horizon)
    if n_obs <= 2 * ms:
        raise ValueError(f"Forecast frame too short (n={n_obs}) for min_shift={ms}")
    return list(range(ms, n_obs - ms + 1, step))


def roll_frame(frame: pd.DataFrame | None, shift: int) -> pd.DataFrame | None:
    """Circularly roll ``frame`` along the time axis by ``shift`` rows, keeping
    its DatetimeIndex and column labels unchanged."""
    if frame is None or shift == 0:
        return frame
    arr = np.roll(frame.to_numpy(), shift, axis=0)
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def run_single_shift(
    shift: int,
    panel: Panel,
    bases: dict[pd.Timestamp, FactorBasis],
    asset_fc: pd.DataFrame,
    factor_fc: pd.DataFrame,
    cell_params: dict[str, BacktestParams],
    start: pd.Timestamp,
    end: pd.Timestamp,
    native_omega_asset: pd.DataFrame | None = None,
    native_omega_factor: pd.DataFrame | None = None,
    contrasts: tuple[tuple[str, str, str], ...] = (("delta_ir_BA", "B", "A"),),
    trade_tol: float = 1e-4,
) -> dict:
    """Run all specified cells under circular shift ``shift`` and return metrics.

    ``cell_params`` maps cell labels (e.g. ``"A"``, ``"B"``, ``"A_star"``) to
    their ``BacktestParams``.  Matched controls like ``"A_star"`` or ``"A_dof"``
    use ``"A"``'s cell structure while applying their own frozen parameters.
    """
    a_rolled = roll_frame(asset_fc, shift)
    f_rolled = roll_frame(factor_fc, shift)
    om_a_rolled = roll_frame(native_omega_asset, shift)
    om_f_rolled = roll_frame(native_omega_factor, shift)

    row: dict[str, float | int] = {"shift": int(shift)}
    irs: dict[str, float] = {}

    for label, prm in cell_params.items():
        base_cell = label[0] if label[0] in CELL_SPEC else label
        spec = CELL_SPEC[base_cell]
        periods = 252.0 / float(prm.horizon)
        a_in = a_rolled if spec["target"] == "asset" else None
        f_in = f_rolled if spec["target"] == "factor" else None
        live = run_cell(
            base_cell, panel, bases, a_in, f_in, prm, start, end,
            neutral=False,
            native_omega_asset=om_a_rolled if spec["target"] == "asset" else None,
            native_omega_factor=om_f_rolled if spec["target"] == "factor" else None,
        )
        ctrl = run_cell(
            base_cell, panel, bases, a_in, f_in, prm, start, end,
            neutral=True, omega_override=live.omega_path,
        )
        va_net = value_added(live.returns_net, ctrl.returns_net)
        va_gross = value_added(live.returns_gross, ctrl.returns_gross)
        ir_net = information_ratio(va_net, periods=periods)
        ir_gross = information_ratio(va_gross, periods=periods)
        irs[label] = ir_net

        row[f"ir_va_{label}"] = ir_net
        row[f"ir_gross_{label}"] = ir_gross
        row[f"va_net_bps_{label}"] = float(va_net.mean() * periods * 1e4)
        row[f"va_gross_bps_{label}"] = float(va_gross.mean() * periods * 1e4)
        row[f"cost_bps_{label}"] = float(live.costs.mean() * periods * 1e4)
        row[f"ctrl_cost_bps_{label}"] = float(ctrl.costs.mean() * periods * 1e4)
        row[f"turnover_{label}"] = float(live.turnover.mean())
        row[f"ctrl_turnover_{label}"] = float(ctrl.turnover.mean())
        row[f"trading_weeks_{label}"] = int((live.turnover > trade_tol).sum())
        row[f"n_periods_{label}"] = int(len(va_net))

    for cname, left, right in contrasts:
        if left in irs and right in irs:
            row[cname] = float(irs[left] - irs[right])
    return row


def run_placebo_enumeration(
    panel: Panel,
    bases: dict[pd.Timestamp, FactorBasis],
    asset_fc: pd.DataFrame,
    factor_fc: pd.DataFrame,
    cell_params: dict[str, BacktestParams],
    start: pd.Timestamp,
    end: pd.Timestamp,
    shifts: list[int] | None = None,
    step: int = 1,
    n_jobs: int = 6,
    native_omega_asset: pd.DataFrame | None = None,
    native_omega_factor: pd.DataFrame | None = None,
    contrasts: tuple[tuple[str, str, str], ...] = (("delta_ir_BA", "B", "A"),),
) -> tuple[dict, pd.DataFrame]:
    """Run observed (shift=0) plus all placebo shifts in parallel via joblib.

    Returns ``(observed_row, placebo_draws_df)``.
    """
    # Align forecast indices so both frames roll by the exact same calendar offset
    common = asset_fc.index.intersection(factor_fc.index)
    a_al = asset_fc.loc[common]
    f_al = factor_fc.loc[common]
    om_a = native_omega_asset.loc[common] if native_omega_asset is not None else None
    om_f = native_omega_factor.loc[common] if native_omega_factor is not None else None

    horizon = next(iter(cell_params.values())).horizon
    if shifts is None:
        shifts = admissible_shifts(len(common), horizon, step=step)

    observed = run_single_shift(
        0, panel, bases, a_al, f_al, cell_params, start, end,
        native_omega_asset=om_a, native_omega_factor=om_f, contrasts=contrasts,
    )

    if n_jobs == 1:
        draws = [
            run_single_shift(
                s, panel, bases, a_al, f_al, cell_params, start, end,
                native_omega_asset=om_a, native_omega_factor=om_f, contrasts=contrasts,
            )
            for s in shifts
        ]
    else:
        draws = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(run_single_shift)(
                s, panel, bases, a_al, f_al, cell_params, start, end,
                native_omega_asset=om_a, native_omega_factor=om_f, contrasts=contrasts,
            )
            for s in shifts
        )
    return observed, pd.DataFrame(draws)


def summarise_placebo(observed_val: float, draws: pd.Series) -> dict[str, float]:
    """Empirical p-value ``(count(>= obs) + 1) / (N + 1)``, percentile, mean, SD, p95."""
    d = draws.dropna().to_numpy(dtype=float)
    n = len(d)
    if n == 0:
        return {"observed": observed_val, "mean": float("nan"), "sd": float("nan"),
                "p50": float("nan"), "p95": float("nan"), "percentile": float("nan"),
                "n_ge": 0, "n_draws": 0, "empirical_p": float("nan")}
    n_ge = int(np.sum(d >= observed_val))
    return {
        "observed": float(observed_val),
        "mean": float(np.mean(d)),
        "sd": float(np.std(d, ddof=1)) if n > 1 else 0.0,
        "p50": float(np.percentile(d, 50)),
        "p95": float(np.percentile(d, 95)),
        "percentile": float(100.0 * np.mean(d < observed_val)),
        "n_ge": n_ge,
        "n_draws": n,
        "empirical_p": float((n_ge + 1) / (n + 1)),
    }
