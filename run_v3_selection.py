"""WP3: Strictly in-sample SELECTION (2000-01-03 to 2009-12-31) pipeline.

Obeys Section 3 Rules 4-7 of V3_REVISION_PLAN.md:
  * Loads data ONLY through 2009-12-31 (never touches RETEST/FORWARD; uses 1990s
    only as rolling 9-year training history for 2000-2009 forecasts, per Rule 5).
  * Stage ``forecasts`` (WP3.1 & WP3.2): generates rolling quarterly forecasts
    at h in {5, 21, 63} for all 4 core forecasters (ridge, lstm,
    patch_itransformer, sys1_dist) + 3 secondary (df_bl, ts_jepa, chronos_bolt_small)
    and selects the primary forecaster strictly from the core set by highest
    mean date-clustered Clark-West t-statistic.
  * Stage ``grid`` (WP3.3 & WP3.4): runs all 192 configurations declared in
    ``config/v3_selection_grid.yaml`` in parallel (6 workers), logs every run to
    ``results/v3/spec_registry.csv`` + parquet VA files, and mechanically applies
    the shared-horizon + per-cell 1-SE selection rule.
  * Stage ``match`` (WP3.5): bisects Omega multiplier (or hurdle fallback) on
    SELECTION to freeze turnover-matched ``A*`` and DoF-matched ``A_dof``.
  * Stage ``placebo`` (WP3.6 / WP8.2): runs circular-shift placebo on SELECTION
    before WP4 freeze to diagnose any zero-skill gross/cost/Omega artifact.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from joblib import Parallel, delayed

from src.backtest import (BacktestParams, build_bases, generate_forecasts,
                          quarter_ends, rebalance_dates, run_cell)
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_ir, clark_west,
                            diebold_mariano, forecast_diagnostics,
                            information_ratio, out_of_sample_r2, value_added)
from src.forecaster import TrainConfig
from src.modern_forecasters import pretrain_ts_jepa
from src.placebo import run_placebo_enumeration, summarise_placebo
from src.registry import record_backtest_run
from src.views import CELL_SPEC

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
GRID_CFG_PATH = ROOT / "config" / "v3_selection_grid.yaml"

TRAIN_HISTORY_START = "1989-01-01"
SEL_START, SEL_END = "2000-01-03", "2009-12-31"
TRAIN_DAYS = 2268  # Fixed 9.0 trading years (WP2.3)

SIMPLICITY_RANK = {"ridge": 0, "sys1_dist": 1, "lstm": 2, "patch_itransformer": 3}


def _omega_window_for(h: int) -> tuple[int, int]:
    om_min = max(6, min(26, int(round(130 / h))))
    om_win = max(12, min(52, int(round(260 / h))))
    return om_win, om_min


def _basis_for(date: pd.Timestamp, bases: dict):
    keys = [d for d in sorted(bases) if d <= date]
    return bases[keys[-1]]


def _chronos_selection_forecasts(panel, bases, rebalances, horizon: int, target: str) -> dict:
    from chronos import BaseChronosPipeline
    from run_chronos_benchmark import predict_chronos_panel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipeline = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small", device_map=device, dtype=dtype
    )
    cal = panel.excess.index
    cols = list(panel.excess.columns) if target == "asset" else ["F1", "F2", "F3"]
    windows, meta, truth = [], [], {}
    t0 = time.time()

    for dt in rebalances:
        win = panel.excess.loc[:dt].tail(60)
        if len(win) < 60:
            continue
        basis = _basis_for(dt, bases)
        arr = win.to_numpy(dtype=np.float32) if target == "asset" else basis.returns(win).to_numpy(dtype=np.float32)
        for j, col in enumerate(cols):
            windows.append(arr[:, j])
            meta.append((dt, col))
        pos = cal.get_loc(dt)
        if pos + horizon < len(cal):
            fut = panel.excess.iloc[pos + 1: pos + 1 + horizon]
            vals = ((1.0 + fut).prod().to_numpy() - 1.0 if target == "asset"
                    else (1.0 + basis.returns(fut)).prod().to_numpy() - 1.0)
            truth[dt] = pd.Series(vals, index=cols)
        else:
            truth[dt] = pd.Series(np.nan, index=cols)

    med, var = predict_chronos_panel(pipeline, windows, horizon=horizon, batch_size=256)
    fc_rows, vr_rows = {}, {}
    for (dt, col), mv, vv in zip(meta, med, var):
        fc_rows.setdefault(dt, {})[col] = mv
        vr_rows.setdefault(dt, {})[col] = vv
    return {
        "forecast": pd.DataFrame(fc_rows).T.sort_index()[cols],
        "variance": pd.DataFrame(vr_rows).T.sort_index()[cols],
        "realised": pd.DataFrame(truth).T.sort_index()[cols],
        "elapsed_s": time.time() - t0,
    }


def get_sel_forecast(panel, bases, model: str, target: str, horizon: int,
                     rebalances: pd.DatetimeIndex, jepa_ckpt: Path,
                     lstm_seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    path = CACHE / f"v3_sel_{model}_{target}_u30_k3_h{horizon}.pkl"
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)

    t0 = time.time()
    if model == "chronos_bolt_small":
        out = _chronos_selection_forecasts(panel, bases, rebalances, horizon, target)
    else:
        om_win, om_min = _omega_window_for(horizon)
        prm = BacktestParams(horizon=horizon, omega_window=om_win, omega_minimum=om_min)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        seeds = lstm_seeds if model == "lstm" else (0, 1, 2)
        cfg = TrainConfig(seeds=seeds, embargo=horizon, device=dev)
        f_kw = {"checkpoint_path": jepa_ckpt} if model == "ts_jepa" else None
        out = generate_forecasts(
            panel, bases, model, target, prm, cfg, rebalances,
            train_days=TRAIN_DAYS, progress=False, forecaster_kwargs=f_kw,
        )
        out["elapsed_s"] = time.time() - t0
    pd.to_pickle(out, path)
    print(f"  trained {path.name} in {out['elapsed_s']:.1f} s", flush=True)
    return out


def stage_forecasts(store: DataStore, panel, bases, grid_cfg: dict) -> dict:
    print("\n=== WP3.1 & WP3.2: SELECTION (2000-2009) Forecasts & Forecaster Selection ===", flush=True)
    jepa_ckpt = CACHE / "ts_jepa_pre2000_u30.pt"
    if not jepa_ckpt.exists():
        pre2000 = store.pre2000_returns(30, cutoff="1999-12-31")
        pretrain_ts_jepa(pre2000, jepa_ckpt, lookback=60, horizon=5, d_embed=32, epochs=25)

    cal = panel.excess.index
    core = grid_cfg["core_forecasters"]
    secondary = grid_cfg["secondary_forecasters"]
    all_models = core + secondary
    horizons = grid_cfg["grid"]["horizon"]

    rows = []
    for h in horizons:
        rebs = rebalance_dates(cal, pd.Timestamp(SEL_START), pd.Timestamp(SEL_END), h)
        for m in all_models:
            role = "core" if m in core else "secondary"
            a_out = get_sel_forecast(panel, bases, m, "asset", h, rebs, jepa_ckpt)
            f_out = get_sel_forecast(panel, bases, m, "factor", h, rebs, jepa_ckpt)
            for tgt, out in (("asset", a_out), ("factor", f_out)):
                idx = out["forecast"].index.intersection(out["realised"].dropna().index)
                idx = idx[(idx >= pd.Timestamp(SEL_START)) & (idx <= pd.Timestamp(SEL_END))]
                fc, rl = out["forecast"].loc[idx], out["realised"].loc[idx]
                cw = clark_west(fc, rl, lag=max(1, min(4, len(idx) // 10)))
                dg = forecast_diagnostics(fc, rl)
                rows.append({
                    "model": m, "role": role, "horizon": h, "target": tgt,
                    "oos_r2_pct": 100.0 * out_of_sample_r2(fc, rl),
                    "cw_t_clustered": cw["statistic"],
                    "cw_p_clustered": cw["p_value"],
                    "cw_t_pooled_invalid": cw["statistic_pooled_invalid"],
                    "se_inflation": cw["inflation"],
                    "ic": dg["ic"], "slope": dg["slope"], "hit_rate": dg["hit_rate"],
                    "n_dates": cw["n_dates"], "elapsed_s": out.get("elapsed_s", np.nan),
                })

    df = pd.DataFrame(rows)
    df.to_csv(V3_DIR / "selection_forecasts.csv", index=False)

    # WP3.2 rule: highest mean date-clustered CW t across asset & factor targets (core set ONLY)
    core_df = df[df["role"] == "core"]
    agg = core_df.groupby("model")["cw_t_clustered"].mean().reset_index()
    agg["simplicity"] = agg["model"].map(SIMPLICITY_RANK)
    # Break exact ties (<1e-6) toward simpler model
    agg["rounded_t"] = agg["cw_t_clustered"].round(6)
    agg = agg.sort_values(["rounded_t", "simplicity"], ascending=[False, True])
    winner = str(agg.iloc[0]["model"])

    print("\n--- WP3.2 Core Forecaster Selection (SELECTION 2000-2009 mean clustered CW t) ---")
    print(agg[["model", "cw_t_clustered", "simplicity"]].to_string(index=False))
    print(f">>> SELECTED PRIMARY FORECASTER (core set): {winner}", flush=True)

    # Also print per-horizon CW t breakdown for transparency
    piv = df.pivot_table(index=["role", "model"], columns=["horizon", "target"], values="cw_t_clustered")
    print("\n--- Full CW t-statistic table (SELECTION 2000-2009) ---")
    print(piv.round(3).to_string())
    return {"winner": winner, "table": df, "agg": agg}


def _eval_one_grid_config(
    cfg_idx: int,
    combo: tuple,
    model: str,
    panel,
    bases: dict,
    a_fc: pd.DataFrame,
    f_fc: pd.DataFrame,
    a_var: pd.DataFrame | None,
    f_var: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[dict]:
    scale_tau, center_pi, drop_f1, slope_sh, kappa, h = combo
    om_win, om_min = _omega_window_for(h)
    prm = BacktestParams(
        horizon=h, omega_window=om_win, omega_minimum=om_min,
        scale_omega_by_tau=scale_tau, center_on_pi=center_pi,
        drop_f1=drop_f1, slope_shrink=slope_sh, tc_hurdle_mult=kappa,
        cost_bp=10.0,
    )
    periods = 252.0 / float(h)
    use_nat = (model == "sys1_dist") and (not scale_tau)
    out_items = []

    for cell in ("A", "B", "C", "D"):
        spec = CELL_SPEC[cell]
        a_in = a_fc if spec["target"] == "asset" else None
        f_in = f_fc if spec["target"] == "factor" else None
        live = run_cell(
            cell, panel, bases, a_in, f_in, prm, start, end, neutral=False,
            native_omega_asset=a_var if (use_nat and spec["target"] == "asset") else None,
            native_omega_factor=f_var if (use_nat and spec["target"] == "factor") else None,
        )
        ctrl = run_cell(
            cell, panel, bases, a_in, f_in, prm, start, end,
            neutral=True, omega_override=live.omega_path,
        )
        va_net = value_added(live.returns_net, ctrl.returns_net)
        va_gross = value_added(live.returns_gross, ctrl.returns_gross)
        ir_net = information_ratio(va_net, periods=periods)
        ir_gross = information_ratio(va_gross, periods=periods)
        s_live = annualised(live.returns_net, periods=periods)
        s_ctrl = annualised(ctrl.returns_net, periods=periods)
        t_weeks = int((live.turnover > 1e-4).sum())

        va_frame = pd.DataFrame({
            "va_net": va_net,
            "va_gross": va_gross,
            "live_net": live.returns_net.reindex(va_net.index),
            "ctrl_net": ctrl.returns_net.reindex(va_net.index),
            "turnover": live.turnover.reindex(va_net.index),
            "ctrl_turnover": ctrl.turnover.reindex(va_net.index),
            "costs": live.costs.reindex(va_net.index),
        })
        meta = {
            "family": "v3_selection_grid",
            "window": "SELECTION",
            "forecaster": model,
            "horizon": int(h),
            "universe": 30,
            "k_factors": 3,
            "factor_basis": "pca_drop_f1" if drop_f1 else "pca_full",
            "scale_omega_by_tau": bool(scale_tau),
            "center_on_pi": bool(center_pi),
            "drop_f1": bool(drop_f1),
            "slope_shrink": bool(slope_sh),
            "tc_hurdle_mult": float(kappa),
            "cost_bp": 10.0,
            "omega_scale": 1.0,
            "long_only": True,
            "seed": 0,
            "cell": cell,
            "is_control": False,
        }
        metrics = {
            "ir_va": float(ir_net) if np.isfinite(ir_net) else np.nan,
            "ir_gross": float(ir_gross) if np.isfinite(ir_gross) else np.nan,
            "va_bps_yr": float(va_net.mean() * periods * 1e4),
            "gross_va_bps_yr": float(va_gross.mean() * periods * 1e4),
            "net_sharpe": float(s_live["sharpe"]),
            "ctrl_sharpe": float(s_ctrl["sharpe"]),
            "mean_turnover": float(live.turnover.mean()),
            "ctrl_turnover": float(ctrl.turnover.mean()),
            "trading_weeks": t_weeks,
            "eff_dof": float(live.diagnostics["effective_dof"].mean()),
            "n_periods": int(len(va_net)),
        }
        out_items.append((meta, va_frame, metrics))
    return out_items


def concentration_stats(va_series: pd.Series, turnover: pd.Series, periods: float) -> dict:
    """WP6.3 concentration statistics for a VA series."""
    v = va_series.dropna()
    tot_bps = float(v.sum() * 1e4)
    n = len(v)
    k1 = max(1, int(np.ceil(0.01 * n)))
    k5 = max(1, int(np.ceil(0.05 * n)))
    sorted_v = np.sort(v.to_numpy())[::-1]
    top1_bps = float(sorted_v[:k1].sum() * 1e4)
    top5_bps = float(sorted_v[:k5].sum() * 1e4)
    by_yr = (v.groupby(v.index.year).sum() * 1e4).round(2).to_dict()
    by_yr = {int(k): float(val) for k, val in by_yr.items()}
    return {
        "total_va_bps": tot_bps,
        "top_1pct_va_bps": top1_bps,
        "top_5pct_va_bps": top5_bps,
        "top_1pct_share": (top1_bps / tot_bps) if abs(tot_bps) > 1e-6 else float("nan"),
        "top_5pct_share": (top5_bps / tot_bps) if abs(tot_bps) > 1e-6 else float("nan"),
        "trading_periods": int((turnover.reindex(v.index) > 1e-4).sum()),
        "total_periods": int(n),
        "mean_turnover": float(turnover.reindex(v.index).mean()),
        "va_by_year_bps": by_yr,
    }


def stage_grid(panel, bases, grid_cfg: dict, winner: str, n_jobs: int = 6) -> dict:
    print(f"\n=== WP3.3 & WP3.4: 192-Config SELECTION Grid for {winner} ({n_jobs} workers) ===", flush=True)
    g = grid_cfg["grid"]
    combos = list(itertools.product(
        g["scale_omega_by_tau"], g["center_on_pi"], g["drop_f1"],
        g["slope_shrink"], g["tc_hurdle_mult"], g["horizon"],
    ))
    print(f"  Total grid configurations: {len(combos)} (x4 cells = {len(combos)*4} cell runs)", flush=True)

    # Load cached selection forecasts per horizon
    fc_by_h = {}
    for h in g["horizon"]:
        a_out = pd.read_pickle(CACHE / f"v3_sel_{winner}_asset_u30_k3_h{h}.pkl")
        f_out = pd.read_pickle(CACHE / f"v3_sel_{winner}_factor_u30_k3_h{h}.pkl")
        fc_by_h[h] = (a_out["forecast"], f_out["forecast"], a_out.get("variance"), f_out.get("variance"))

    t0 = time.time()
    start, end = pd.Timestamp(SEL_START), pd.Timestamp(SEL_END)
    results_nested = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_eval_one_grid_config)(
            idx, combo, winner, panel, bases,
            fc_by_h[combo[5]][0], fc_by_h[combo[5]][1],
            fc_by_h[combo[5]][2], fc_by_h[combo[5]][3],
            start, end,
        )
        for idx, combo in enumerate(combos)
    )
    print(f"  192-config grid finished in {(time.time() - t0)/60:.2f} min", flush=True)

    # Record every run sequentially to spec_registry.csv + VA parquets
    reg_rows = []
    va_lookup: dict[str, pd.DataFrame] = {}
    for items in results_nested:
        for meta, va_frame, metrics in items:
            rec = record_backtest_run(meta, va_frame, metrics)
            reg_rows.append(rec)
            va_lookup[rec["spec_id"]] = va_frame

    df = pd.DataFrame(reg_rows)
    df.to_csv(V3_DIR / "selection_grid_summary.csv", index=False)

    # WP3.4 Selection rule:
    # 1) Shared horizon h* maximising 0.5 * (max IR_A(h) + max IR_B(h))
    h_scores = {}
    for h in g["horizon"]:
        sub = df[(df["horizon"] == h) & np.isfinite(df["ir_va"])]
        best_a = float(sub[sub["cell"] == "A"]["ir_va"].max())
        best_b = float(sub[sub["cell"] == "B"]["ir_va"].max())
        h_scores[int(h)] = {"best_ir_A": best_a, "best_ir_B": best_b, "mean_AB": 0.5 * (best_a + best_b)}
    h_star = max(h_scores, key=lambda hh: h_scores[hh]["mean_AB"])
    print("\n--- WP3.4 Shared Horizon Scores (SELECTION) ---")
    for hh, sc in h_scores.items():
        print(f"  h={hh:2d}: best_A={sc['best_ir_A']:+.4f}, best_B={sc['best_ir_B']:+.4f}, mean={sc['mean_AB']:+.4f}")
    print(f">>> SELECTED SHARED HORIZON: h* = {h_star} trading days", flush=True)

    # 2) Per-cell highest net IR(VA), then 1-SE rule choosing lowest mean turnover
    periods = 252.0 / float(h_star)
    chosen_cells = {}
    for cell in ("A", "B", "C", "D"):
        sub = df[(df["horizon"] == h_star) & (df["cell"] == cell) & np.isfinite(df["ir_va"])].copy()
        # Sort by ir_va descending
        sub = sub.sort_values("ir_va", ascending=False)
        best_row = sub.iloc[0]
        best_va = va_lookup[best_row["spec_id"]]["va_net"]
        boot = bootstrap_ir(best_va, n_boot=10000, seed=0, periods=periods)
        se = float(boot["se"])
        thresh = float(best_row["ir_va"]) - se

        within_1se = sub[sub["ir_va"] >= thresh].copy()
        # Lowest mean turnover within 1 SE (break ties by higher IR)
        # Note: exclude strictly zero-trade configs (mean_turnover == 0 -> undefined active strategy)
        # only if non-zero candidates exist; log whether any 0-trade candidate was in 1-SE band!
        zero_trade_in_band = int((within_1se["trading_weeks"] == 0).sum())
        candidates = within_1se[within_1se["trading_weeks"] > 0]
        if len(candidates) == 0:
            candidates = within_1se
        picked = candidates.sort_values(["mean_turnover", "ir_va"], ascending=[True, False]).iloc[0]
        picked_va = va_lookup[picked["spec_id"]]
        conc = concentration_stats(picked_va["va_net"], picked_va["turnover"], periods)

        chosen_cells[cell] = {
            "best_spec_id": str(best_row["spec_id"]),
            "best_ir_va": float(best_row["ir_va"]),
            "best_se": se,
            "one_se_threshold": thresh,
            "n_within_1se": int(len(within_1se)),
            "zero_trade_in_1se": zero_trade_in_band,
            "picked_spec_id": str(picked["spec_id"]),
            "scale_omega_by_tau": bool(picked["scale_omega_by_tau"]),
            "center_on_pi": bool(picked["center_on_pi"]),
            "drop_f1": bool(picked["drop_f1"]),
            "slope_shrink": bool(picked["slope_shrink"]),
            "tc_hurdle_mult": float(picked["tc_hurdle_mult"]),
            "ir_va": float(picked["ir_va"]),
            "va_bps_yr": float(picked["va_bps_yr"]),
            "mean_turnover": float(picked["mean_turnover"]),
            "trading_weeks": int(picked["trading_weeks"]),
            "eff_dof": float(picked["eff_dof"]),
            "concentration": conc,
        }
        print(f"  Cell {cell}: best IR={best_row['ir_va']:+.3f} (SE={se:.3f}, thresh={thresh:+.3f}, "
              f"in_1se={len(within_1se)}) -> picked IR={picked['ir_va']:+.3f}, "
              f"turn={picked['mean_turnover']:.4f}, trades={int(picked['trading_weeks'])}, "
              f"flags=(tau={picked['scale_omega_by_tau']}, ctr={picked['center_on_pi']}, "
              f"noF1={picked['drop_f1']}, slp={picked['slope_shrink']}, k={picked['tc_hurdle_mult']})",
              flush=True)

    payload = {
        "forecaster": winner,
        "train_days": TRAIN_DAYS,
        "horizon": int(h_star),
        "horizon_scores": h_scores,
        "cells": chosen_cells,
    }
    (V3_DIR / "selection_chosen.json").write_text(json.dumps(payload, indent=2))
    return payload


def _eval_cell_a_variant(panel, bases, a_fc, prm: BacktestParams,
                         start: pd.Timestamp, end: pd.Timestamp,
                         a_var: pd.DataFrame | None = None):
    live = run_cell("A", panel, bases, a_fc, None, prm, start, end, neutral=False,
                    native_omega_asset=a_var)
    ctrl = run_cell("A", panel, bases, a_fc, None, prm, start, end, neutral=True,
                    omega_override=live.omega_path)
    return live, ctrl


def stage_match(panel, bases, chosen: dict) -> dict:
    """WP3.5: Bisect A* (turnover-matched) and A_dof (DoF-matched) on SELECTION."""
    print("\n=== WP3.5: Matching Controls A* (Turnover) and A_dof (Eff. DoF) on SELECTION ===", flush=True)
    winner = chosen["forecaster"]
    h = int(chosen["horizon"])
    om_win, om_min = _omega_window_for(h)
    a_cfg = chosen["cells"]["A"]
    b_cfg = chosen["cells"]["B"]
    target_turn = float(b_cfg["mean_turnover"])
    target_dof = float(b_cfg["eff_dof"])

    a_out = pd.read_pickle(CACHE / f"v3_sel_{winner}_asset_u30_k3_h{h}.pkl")
    a_fc = a_out["forecast"]
    a_var = a_out.get("variance") if (winner == "sys1_dist" and not a_cfg["scale_omega_by_tau"]) else None
    start, end = pd.Timestamp(SEL_START), pd.Timestamp(SEL_END)
    periods = 252.0 / float(h)

    def make_a_params(omega_scale: float = 1.0, kappa: float | None = None) -> BacktestParams:
        return BacktestParams(
            horizon=h, omega_window=om_win, omega_minimum=om_min,
            scale_omega_by_tau=a_cfg["scale_omega_by_tau"],
            center_on_pi=a_cfg["center_on_pi"],
            drop_f1=a_cfg["drop_f1"],
            slope_shrink=a_cfg["slope_shrink"],
            tc_hurdle_mult=a_cfg["tc_hurdle_mult"] if kappa is None else kappa,
            cost_bp=10.0, omega_scale=omega_scale,
        )

    # --- 1. A_dof: bisect log10(omega_scale) in [-3, 6] until mean eff_dof matches target_dof within 2%
    def eval_dof(log_m: float) -> tuple[float, object, object]:
        live, ctrl = _eval_cell_a_variant(panel, bases, a_fc, make_a_params(10.0 ** log_m), start, end, a_var)
        return float(live.diagnostics["effective_dof"].mean()), live, ctrl

    lo, hi = -3.0, 6.0
    dof_lo, _, _ = eval_dof(lo)
    dof_hi, _, _ = eval_dof(hi)
    # Larger omega_scale -> smaller eff_dof (monotone decreasing)
    best_dof_res = None
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        val, live, ctrl = eval_dof(mid)
        best_dof_res = (10.0 ** mid, val, live, ctrl)
        if target_dof > 0 and abs(val - target_dof) / target_dof <= 0.015:
            break
        if val > target_dof:
            lo = mid
        else:
            hi = mid
    m_dof, achieved_dof, live_dof, ctrl_dof = best_dof_res
    print(f"  A_dof: target_dof={target_dof:.4f}, achieved={achieved_dof:.4f} at omega_scale={m_dof:.4f}", flush=True)

    # --- 2. A*: bisect log10(omega_scale) in [-2, 4] (m <= 1e4) until mean_turnover matches target_turn within 2%
    def eval_turn_omega(log_m: float):
        live, ctrl = _eval_cell_a_variant(panel, bases, a_fc, make_a_params(10.0 ** log_m), start, end, a_var)
        return float(live.turnover.mean()), live, ctrl

    t_hi_m, live_1e4, ctrl_1e4 = eval_turn_omega(4.0)
    t_lo_m, live_001, ctrl_001 = eval_turn_omega(-2.0)

    if min(t_lo_m, t_hi_m) <= target_turn <= max(t_lo_m, t_hi_m):
        lever = "omega_scale"
        lo, hi = -2.0, 4.0
        # Larger omega_scale -> smaller turnover (monotone decreasing)
        best_star = None
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            val, live, ctrl = eval_turn_omega(mid)
            best_star = (10.0 ** mid, a_cfg["tc_hurdle_mult"], val, live, ctrl)
            if target_turn > 0 and abs(val - target_turn) / target_turn <= 0.015:
                break
            if val > target_turn:
                lo = mid
            else:
                hi = mid
        m_star, k_star, achieved_turn, live_star, ctrl_star = best_star
    else:
        # Fallback per WP3.5: match on Cell A's hurdle kappa instead
        lever = "tc_hurdle_mult"
        m_star = 1.0
        lo, hi = 0.0, 5.0
        best_star = None
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            live, ctrl = _eval_cell_a_variant(panel, bases, a_fc, make_a_params(1.0, kappa=mid), start, end, a_var)
            val = float(live.turnover.mean())
            best_star = (1.0, mid, val, live, ctrl)
            if target_turn > 0 and abs(val - target_turn) / target_turn <= 0.015:
                break
            if val > target_turn:
                lo = mid
            else:
                hi = mid
        m_star, k_star, achieved_turn, live_star, ctrl_star = best_star

    print(f"  A*   : target_turn={target_turn:.5f}, achieved={achieved_turn:.5f} via {lever} "
          f"(omega_scale={m_star:.4f}, kappa={k_star:.4f})", flush=True)

    # Record A* and A_dof in spec_registry.csv
    matched = {}
    for lbl, om_sc, kap, live, ctrl, lvr in (
        ("A_star", m_star, k_star, live_star, ctrl_star, lever),
        ("A_dof", m_dof, a_cfg["tc_hurdle_mult"], live_dof, ctrl_dof, "omega_scale"),
    ):
        va_net = value_added(live.returns_net, ctrl.returns_net)
        va_gross = value_added(live.returns_gross, ctrl.returns_gross)
        va_frame = pd.DataFrame({
            "va_net": va_net, "va_gross": va_gross,
            "live_net": live.returns_net.reindex(va_net.index),
            "ctrl_net": ctrl.returns_net.reindex(va_net.index),
            "turnover": live.turnover.reindex(va_net.index),
            "ctrl_turnover": ctrl.turnover.reindex(va_net.index),
            "costs": live.costs.reindex(va_net.index),
        })
        meta = {
            "family": "v3_selection_matched", "window": "SELECTION", "forecaster": winner,
            "horizon": h, "universe": 30, "k_factors": 3,
            "factor_basis": "pca_drop_f1" if a_cfg["drop_f1"] else "pca_full",
            "scale_omega_by_tau": a_cfg["scale_omega_by_tau"],
            "center_on_pi": a_cfg["center_on_pi"], "drop_f1": a_cfg["drop_f1"],
            "slope_shrink": a_cfg["slope_shrink"], "tc_hurdle_mult": float(kap),
            "cost_bp": 10.0, "omega_scale": float(om_sc), "long_only": True,
            "seed": 0, "cell": lbl, "is_control": False,
        }
        metrics = {
            "ir_va": float(information_ratio(va_net, periods=periods)),
            "ir_gross": float(information_ratio(va_gross, periods=periods)),
            "va_bps_yr": float(va_net.mean() * periods * 1e4),
            "gross_va_bps_yr": float(va_gross.mean() * periods * 1e4),
            "net_sharpe": float(annualised(live.returns_net, periods=periods)["sharpe"]),
            "ctrl_sharpe": float(annualised(ctrl.returns_net, periods=periods)["sharpe"]),
            "mean_turnover": float(live.turnover.mean()),
            "ctrl_turnover": float(ctrl.turnover.mean()),
            "trading_weeks": int((live.turnover > 1e-4).sum()),
            "eff_dof": float(live.diagnostics["effective_dof"].mean()),
            "n_periods": int(len(va_net)),
        }
        rec = record_backtest_run(meta, va_frame, metrics)
        matched[lbl] = {
            "spec_id": rec["spec_id"],
            "lever": lvr,
            "omega_scale": float(om_sc),
            "tc_hurdle_mult": float(kap),
            "achieved_turnover": float(live.turnover.mean()),
            "achieved_dof": float(live.diagnostics["effective_dof"].mean()),
            "ir_va": metrics["ir_va"],
            "va_bps_yr": metrics["va_bps_yr"],
        }

    chosen["matched_controls"] = matched
    (V3_DIR / "selection_chosen.json").write_text(json.dumps(chosen, indent=2))
    return chosen


def stage_placebo(panel, bases, chosen: dict, n_jobs: int = 6) -> dict:
    """WP3.6 / WP8.2: Run placebo analysis on SELECTION before WP4 freeze."""
    print("\n=== WP3.6 & WP8.2: Pre-Freeze Placebo Diagnosis on SELECTION ===", flush=True)
    winner = chosen["forecaster"]
    h = int(chosen["horizon"])
    om_win, om_min = _omega_window_for(h)
    a_out = pd.read_pickle(CACHE / f"v3_sel_{winner}_asset_u30_k3_h{h}.pkl")
    f_out = pd.read_pickle(CACHE / f"v3_sel_{winner}_factor_u30_k3_h{h}.pkl")

    def prm_for(c_dict: dict, om_scale: float = 1.0, kap_override: float | None = None) -> BacktestParams:
        return BacktestParams(
            horizon=h, omega_window=om_win, omega_minimum=om_min,
            scale_omega_by_tau=c_dict["scale_omega_by_tau"],
            center_on_pi=c_dict["center_on_pi"],
            drop_f1=c_dict["drop_f1"],
            slope_shrink=c_dict["slope_shrink"],
            tc_hurdle_mult=c_dict["tc_hurdle_mult"] if kap_override is None else kap_override,
            cost_bp=10.0, omega_scale=om_scale,
        )

    a_cfg = chosen["cells"]["A"]
    b_cfg = chosen["cells"]["B"]
    ms = chosen["matched_controls"]["A_star"]
    md = chosen["matched_controls"]["A_dof"]

    cell_params = {
        "A": prm_for(a_cfg),
        "B": prm_for(b_cfg),
        "A_star": prm_for(a_cfg, om_scale=ms["omega_scale"], kap_override=ms["tc_hurdle_mult"]),
        "A_dof": prm_for(a_cfg, om_scale=md["omega_scale"], kap_override=md["tc_hurdle_mult"]),
    }
    step = 2 if h == 5 else 1
    obs, draws = run_placebo_enumeration(
        panel, bases, a_out["forecast"], f_out["forecast"],
        cell_params, pd.Timestamp(SEL_START), pd.Timestamp(SEL_END),
        step=step, n_jobs=n_jobs,
        contrasts=(("delta_ir_BA", "B", "A"), ("delta_ir_BAstar", "B", "A_star"), ("delta_ir_BAdof", "B", "A_dof")),
    )
    draws.to_csv(V3_DIR / "selection_placebo_draws.csv", index=False)

    diag = {"n_shifts": int(len(draws)), "horizon": h, "observed": obs, "summary": {}, "decomposition": {}}
    for stat in ("delta_ir_BA", "delta_ir_BAstar", "ir_va_A", "ir_va_B", "ir_va_A_star"):
        diag["summary"][stat] = summarise_placebo(float(obs[stat]), draws[stat])
    for lbl in ("A", "B", "A_star", "A_dof"):
        diag["decomposition"][lbl] = {
            "live_ir_net": float(obs[f"ir_va_{lbl}"]),
            "live_ir_gross": float(obs[f"ir_gross_{lbl}"]),
            "live_va_net_bps": float(obs[f"va_net_bps_{lbl}"]),
            "live_va_gross_bps": float(obs[f"va_gross_bps_{lbl}"]),
            "live_cost_bps": float(obs[f"cost_bps_{lbl}"]),
            "live_turnover": float(obs[f"turnover_{lbl}"]),
            "live_trading_weeks": int(obs[f"trading_weeks_{lbl}"]),
            "placebo_mean_ir_net": float(draws[f"ir_va_{lbl}"].mean()),
            "placebo_mean_ir_gross": float(draws[f"ir_gross_{lbl}"].mean()),
            "placebo_mean_va_net_bps": float(draws[f"va_net_bps_{lbl}"].mean()),
            "placebo_mean_va_gross_bps": float(draws[f"va_gross_bps_{lbl}"].mean()),
            "placebo_mean_cost_bps": float(draws[f"cost_bps_{lbl}"].mean()),
            "placebo_mean_ctrl_cost_bps": float(draws[f"ctrl_cost_bps_{lbl}"].mean()),
            "placebo_mean_turnover": float(draws[f"turnover_{lbl}"].mean()),
            "placebo_mean_trading_weeks": float(draws[f"trading_weeks_{lbl}"].mean()),
        }
        d = diag["decomposition"][lbl]
        print(f"  [{lbl:6s}] Placebo mean IR_net={d['placebo_mean_ir_net']:+.3f} "
              f"(IR_gross={d['placebo_mean_ir_gross']:+.3f}) | "
              f"gross_VA={d['placebo_mean_va_gross_bps']:+.1f} bps/yr, "
              f"net_VA={d['placebo_mean_va_net_bps']:+.1f} bps/yr, "
              f"cost_diff={d['placebo_mean_cost_bps'] - d['placebo_mean_ctrl_cost_bps']:+.1f} bps/yr | "
              f"turn live={d['live_turnover']:.4f} vs placebo={d['placebo_mean_turnover']:.4f}",
              flush=True)

    (V3_DIR / "selection_placebo_diagnosis.json").write_text(json.dumps(diag, indent=2))
    print(f"  SELECTION dIR(B-A) obs={obs['delta_ir_BA']:+.3f} vs placebo mean={diag['summary']['delta_ir_BA']['mean']:+.3f} "
          f"(pct={diag['summary']['delta_ir_BA']['percentile']:.1f}%, p={diag['summary']['delta_ir_BA']['empirical_p']:.3f})")
    print(f"  SELECTION dIR(B-A*) obs={obs['delta_ir_BAstar']:+.3f} vs placebo mean={diag['summary']['delta_ir_BAstar']['mean']:+.3f} "
          f"(pct={diag['summary']['delta_ir_BAstar']['percentile']:.1f}%, p={diag['summary']['delta_ir_BAstar']['empirical_p']:.3f})")
    return diag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("forecasts", "grid", "match", "placebo", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    V3_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    grid_cfg = yaml.safe_load(GRID_CFG_PATH.read_text())

    # Strictly load ONLY up to 2009-12-31 (Rule 4 & Rule 5)
    store = DataStore(RAW, TRAIN_HISTORY_START, SEL_END)
    panel = store.panel(30)
    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("1999-12-01"), pd.Timestamp(SEL_END))
    bases = build_bases(panel, retrain, 3, 504)

    if args.stage in ("forecasts", "all"):
        fc_res = stage_forecasts(store, panel, bases, grid_cfg)
        winner = fc_res["winner"]
    else:
        df_fc = pd.read_csv(V3_DIR / "selection_forecasts.csv")
        core_df = df_fc[df_fc["role"] == "core"]
        agg = core_df.groupby("model")["cw_t_clustered"].mean().reset_index()
        agg["simplicity"] = agg["model"].map(SIMPLICITY_RANK)
        agg["rounded_t"] = agg["cw_t_clustered"].round(6)
        winner = str(agg.sort_values(["rounded_t", "simplicity"], ascending=[False, True]).iloc[0]["model"])

    if args.stage in ("grid", "all"):
        chosen = stage_grid(panel, bases, grid_cfg, winner, n_jobs=args.jobs)
    else:
        chosen = json.loads((V3_DIR / "selection_chosen.json").read_text())

    if args.stage in ("match", "all"):
        chosen = stage_match(panel, bases, chosen)

    if args.stage in ("placebo", "all"):
        stage_placebo(panel, bases, chosen, n_jobs=args.jobs)


if __name__ == "__main__":
    main()
