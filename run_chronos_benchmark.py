"""Zero-shot Time-Series Foundation Model benchmark: Chronos-Bolt-Small (~190 MB).

Runs ``amazon/chronos-bolt-small`` strictly zero-shot (zero quarterly training)
across all weekly evaluation dates (2009-2024 so Omega burn-in works cleanly,
scored over 2010-2024) on:
  * 30 US industry daily excess return series (Cell A/C forecaster)
  * 3 Marchenko-Pastur PCA factor return series (Cell B/D forecaster)

For every 60-day daily context window, Chronos-Bolt predicts the next 5 daily
steps across 9 calibrated quantiles (q10..q90) in a single forward pass.
Summing/compounding the 5-day quantile trajectory yields:
  * Point forecast  : median cumulative 5-day excess return (q50)
  * Native Omega    : variance implied by the inter-decile spread
                      ((q90 - q10) / 2.563103)^2

Saves cached forecasts to ``results/cache/pub_chronos_bolt_*.pkl`` and tables
to ``results/tables/pub_tab07_chronos_forecast.csv`` and
``results/tables/pub_tab07b_chronos_portfolio.csv``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from src.backtest import (BacktestParams, build_bases, quarter_ends,
                          rebalance_dates, run_cell)
from src.data_loader import DataStore
from src.evaluation import (PERIODS_PER_YEAR, annualised, bootstrap_delta_ir,
                            clark_west, deflated_sharpe, forecast_diagnostics,
                            information_ratio, out_of_sample_r2, value_added)
from src.views import CELL_SPEC

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
TABLES = ROOT / "results" / "tables"

SAMPLE_START, EVAL_START, SAMPLE_END = "2000-01-03", "2010-01-04", "2024-12-31"
Z_90_10 = 2.5631031310892007  # Phi^-1(0.9) - Phi^-1(0.1)


def _basis_for(date: pd.Timestamp, bases: dict):
    keys = [d for d in sorted(bases) if d <= date]
    return bases[keys[-1]]


def predict_chronos_panel(pipeline: BaseChronosPipeline,
                          windows: list[np.ndarray],
                          horizon: int = 5,
                          batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Batched zero-shot Chronos-Bolt inference on univariate windows.

    ``windows`` is a list of M arrays each of shape ``(lookback,)``.
    Returns ``(median_5d, var_5d)`` each of shape ``(M,)``.
    """
    n = len(windows)
    med_out = np.empty(n, dtype=np.float64)
    var_out = np.empty(n, dtype=np.float64)

    for s in range(0, n, batch_size):
        batch = torch.tensor(np.stack(windows[s: s + batch_size]), dtype=torch.float32)
        # Chronos-Bolt returns quantile forecasts of shape (B, n_quantiles=9, prediction_length)
        # Quantile levels are [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        q_preds = pipeline.predict(batch, prediction_length=horizon).cpu().numpy()
        # Compound 5-day path per quantile (exact for q50; inter-decile spread for variance)
        q50 = np.prod(1.0 + q_preds[:, 4, :], axis=1) - 1.0
        q10 = np.prod(1.0 + q_preds[:, 0, :], axis=1) - 1.0
        q90 = np.prod(1.0 + q_preds[:, 8, :], axis=1) - 1.0
        sd_est = np.maximum((q90 - q10) / Z_90_10, 1e-5)
        med_out[s: s + len(q50)] = q50
        var_out[s: s + len(q50)] = sd_est ** 2
    return med_out, var_out


def run_chronos_zero_shot():
    CACHE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
    panel = store.panel(30)
    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
    bases = build_bases(panel, retrain, 3, 504)
    rebalances = rebalance_dates(cal, pd.Timestamp("2009-01-05"), pd.Timestamp(SAMPLE_END), 5)

    a_cache = CACHE / "pub_chronos_bolt_asset_u30_k3_h5.pkl"
    f_cache = CACHE / "pub_chronos_bolt_factor_u30_k3_h5.pkl"

    if a_cache.exists() and f_cache.exists():
        print("Cache hit for Chronos-Bolt-Small forecasts.", flush=True)
        a_out = pd.read_pickle(a_cache)
        f_out = pd.read_pickle(f_cache)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        print(f"Loading amazon/chronos-bolt-small on {device} ({dtype})...", flush=True)
        t_load = time.time()
        pipeline = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-bolt-small",
            device_map=device,
            dtype=dtype,
        )
        print(f"  loaded in {time.time() - t_load:.1f} s", flush=True)

        # ---- 1. Asset target (30 industries x ~804 dates = ~24,120 windows)
        t0 = time.time()
        a_windows, a_meta = [], []
        a_truth = {}
        for dt in rebalances:
            win = panel.excess.loc[:dt].tail(60)
            if len(win) < 60:
                continue
            arr = win.to_numpy(dtype=np.float32)
            for j, col in enumerate(panel.excess.columns):
                a_windows.append(arr[:, j])
                a_meta.append((dt, col))
            pos = cal.get_loc(dt)
            if pos + 5 < len(cal):
                fut = panel.excess.iloc[pos + 1: pos + 6]
                a_truth[dt] = pd.Series((1.0 + fut).prod().to_numpy() - 1.0,
                                        index=panel.excess.columns)
            else:
                a_truth[dt] = pd.Series(np.nan, index=panel.excess.columns)

        med_a, var_a = predict_chronos_panel(pipeline, a_windows, horizon=5, batch_size=256)
        a_elapsed = time.time() - t0
        a_fc_rows, a_vr_rows = {}, {}
        for (dt, col), m_val, v_val in zip(a_meta, med_a, var_a):
            a_fc_rows.setdefault(dt, {})[col] = m_val
            a_vr_rows.setdefault(dt, {})[col] = v_val
        a_out = {
            "forecast": pd.DataFrame(a_fc_rows).T.sort_index()[panel.excess.columns],
            "variance": pd.DataFrame(a_vr_rows).T.sort_index()[panel.excess.columns],
            "realised": pd.DataFrame(a_truth).T.sort_index()[panel.excess.columns],
            "elapsed_s": a_elapsed,
        }
        pd.to_pickle(a_out, a_cache)
        print(f"  Chronos-Bolt asset ({len(a_windows)} windows) finished in {a_elapsed:.1f} s", flush=True)

        # ---- 2. Factor target (3 PCA factors x ~804 dates = ~2,412 windows)
        t1 = time.time()
        f_windows, f_meta = [], []
        f_truth = {}
        f_cols = ["F1", "F2", "F3"]
        for dt in rebalances:
            win = panel.excess.loc[:dt].tail(60)
            if len(win) < 60:
                continue
            basis = _basis_for(dt, bases)
            f_arr = basis.returns(win).to_numpy(dtype=np.float32)
            for j, col in enumerate(f_cols):
                f_windows.append(f_arr[:, j])
                f_meta.append((dt, col))
            pos = cal.get_loc(dt)
            if pos + 5 < len(cal):
                fut = basis.returns(panel.excess.iloc[pos + 1: pos + 6])
                f_truth[dt] = pd.Series((1.0 + fut).prod().to_numpy() - 1.0, index=f_cols)
            else:
                f_truth[dt] = pd.Series(np.nan, index=f_cols)

        med_f, var_f = predict_chronos_panel(pipeline, f_windows, horizon=5, batch_size=256)
        f_elapsed = time.time() - t1
        f_fc_rows, f_vr_rows = {}, {}
        for (dt, col), m_val, v_val in zip(f_meta, med_f, var_f):
            f_fc_rows.setdefault(dt, {})[col] = m_val
            f_vr_rows.setdefault(dt, {})[col] = v_val
        f_out = {
            "forecast": pd.DataFrame(f_fc_rows).T.sort_index()[f_cols],
            "variance": pd.DataFrame(f_vr_rows).T.sort_index()[f_cols],
            "realised": pd.DataFrame(f_truth).T.sort_index()[f_cols],
            "elapsed_s": f_elapsed,
        }
        pd.to_pickle(f_out, f_cache)
        print(f"  Chronos-Bolt factor ({len(f_windows)} windows) finished in {f_elapsed:.1f} s", flush=True)

    # ---- Forecast evaluation (2010-2024)
    fc_rows = []
    for tgt_lbl, out in (("asset", a_out), ("factor", f_out)):
        idx = out["forecast"].index.intersection(out["realised"].index)
        idx = idx[idx >= pd.Timestamp(EVAL_START)]
        fc, rl = out["forecast"].loc[idx], out["realised"].loc[idx]
        cw = clark_west(fc, rl)
        dg = forecast_diagnostics(fc, rl)
        row = {
            "model": "chronos_bolt_small",
            "target": tgt_lbl,
            "oos_r2_pct": 100.0 * out_of_sample_r2(fc, rl),
            "cw_t_clustered": cw["statistic"],
            "cw_p_clustered": cw["p_value"],
            "cw_t_pooled_invalid": cw["statistic_pooled_invalid"],
            "se_inflation": cw["inflation"],
            "ic": dg["ic"],
            "slope": dg["slope"],
            "hit_rate": dg["hit_rate"],
            "elapsed_s": out.get("elapsed_s", np.nan),
        }
        fc_rows.append(row)
        print(f"  Chronos-Bolt {tgt_lbl:6s}: R2={row['oos_r2_pct']:+.3f}% "
              f"CW_t={row['cw_t_clustered']:.2f} (p={row['cw_p_clustered']:.4f}) "
              f"IC={row['ic']:.4f} slope={row['slope']:.3f}", flush=True)
    pd.DataFrame(fc_rows).to_csv(TABLES / "pub_tab07_chronos_forecast.csv", index=False)

    # ---- Portfolio 2x2 evaluation (Stage I M7 vs Stage II Repaired + Native Quantile Omega)
    start, end = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)
    specs = [
        ("chronos_bolt|M7_baseline", BacktestParams(), False),
        ("chronos_bolt|S2_mse_h0", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.0), False),
        ("chronos_bolt|S2_native_h0", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.0), True),
        ("chronos_bolt|S2_native_h0.25", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25), True),
        ("chronos_bolt|S2_native_h0.50", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.50), True),
    ]
    heads = []
    for tag, prm, use_nat in specs:
        added, stats_map = {}, {}
        for cell in ("A", "B", "C", "D"):
            spec = CELL_SPEC[cell]
            a = a_out["forecast"] if spec["target"] == "asset" else None
            f = f_out["forecast"] if spec["target"] == "factor" else None
            live = run_cell(
                cell, panel, bases, a, f, prm, start, end, neutral=False,
                native_omega_asset=a_out["variance"] if use_nat else None,
                native_omega_factor=f_out["variance"] if use_nat else None,
            )
            ctrl = run_cell(
                cell, panel, bases, a, f, prm, start, end,
                neutral=True, omega_override=live.omega_path,
            )
            va = value_added(live.returns_net, ctrl.returns_net)
            added[cell] = va
            stats_map[cell] = {
                "sharpe": annualised(live.returns_net)["sharpe"],
                "ctrl_sharpe": annualised(ctrl.returns_net)["sharpe"],
                "ir_va": information_ratio(va),
                "va_bps": float(va.mean() * PERIODS_PER_YEAR * 1e4),
                "turn": float(live.turnover.mean()),
                "dof": float(live.diagnostics["effective_dof"].mean()),
                "dsr": deflated_sharpe(annualised(live.returns_net)["sharpe"], len(live.returns_net), 24),
            }
        boot = bootstrap_delta_ir(added["A"], added["B"], n_boot=2000, seed=0)
        head = {
            "spec": tag,
            "sharpe_A": stats_map["A"]["sharpe"],
            "sharpe_B": stats_map["B"]["sharpe"],
            "sharpe_C": stats_map["C"]["sharpe"],
            "sharpe_D": stats_map["D"]["sharpe"],
            "ctrl_sharpe": stats_map["B"]["ctrl_sharpe"],
            "ir_va_A": stats_map["A"]["ir_va"],
            "ir_va_B": stats_map["B"]["ir_va"],
            "va_bps_A": stats_map["A"]["va_bps"],
            "va_bps_B": stats_map["B"]["va_bps"],
            "delta_ir_BA": boot["delta_ir"],
            "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"],
            "p_value": boot["p_value"],
            "turn_A": stats_map["A"]["turn"],
            "turn_B": stats_map["B"]["turn"],
            "dof_A": stats_map["A"]["dof"],
            "dof_B": stats_map["B"]["dof"],
            "dsr_B": stats_map["B"]["dsr"],
        }
        heads.append(head)
        print(f"  {tag:30s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
              f"(ctrl={head['ctrl_sharpe']:.3f}) | IR(VA) A={head['ir_va_A']:+.3f} "
              f"B={head['ir_va_B']:+.3f} | dIR={head['delta_ir_BA']:+.3f} "
              f"(p={head['p_value']:.3f}) | turn B={head['turn_B']:.3f} | dof B={head['dof_B']:.2f}",
              flush=True)

    pd.DataFrame(heads).to_csv(TABLES / "pub_tab07b_chronos_portfolio.csv", index=False)
    print("Saved Chronos-Bolt-Small tables to results/tables/pub_tab07*.csv", flush=True)


if __name__ == "__main__":
    run_chronos_zero_shot()
