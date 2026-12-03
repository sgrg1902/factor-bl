"""WP5 + WP8: Confirmatory window runner reading ONLY ``config/v3_freeze.yaml``.

Usage:
    python run_v3_confirm.py --window BACKWARD --jobs 6
    python run_v3_confirm.py --window FORWARD --jobs 6
    python run_v3_confirm.py --window RETEST --jobs 6

Produces:
  * Appends all cell runs (A, B, C, D, A_star, A_dof, plus BACKWARD 25/50 bp
    sensitivity and secondary forecasters per D2) to ``results/v3/spec_registry.csv``
    and ``results/v3/va/<spec_id>.parquet``.
  * Saves placebo draws to ``results/v3/placebo_<WINDOW>.csv``.
  * Saves complete structured summary (forecast tests, portfolio stats,
    bootstrap CIs, placebo summaries, VA by year, leave-one-year-out dIR,
    crash-window analysis WP8.3, and fundamental-law decomposition WP8.1) to
    ``results/v3/confirm_<WINDOW>.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.backtest import (BacktestParams, build_bases, generate_forecasts,
                          quarter_ends, rebalance_dates, run_cell)
from src.black_litterman import equilibrium_prior, ewma_covariance, posterior
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_delta_ir, bootstrap_ir,
                            clark_west, diebold_mariano, forecast_diagnostics,
                            information_ratio, out_of_sample_r2, value_added)
from src.factors import drop_market_factor
from src.forecaster import TrainConfig
from src.placebo import run_placebo_enumeration, summarise_placebo
from src.registry import record_backtest_run
from src.sample_lock import freeze_is_valid
from src.views import CELL_SPEC, build_p, build_q

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
FREEZE_PATH = ROOT / "config" / "v3_freeze.yaml"


def _basis_for(date: pd.Timestamp, bases: dict):
    keys = [d for d in sorted(bases) if d <= date]
    return bases[keys[-1]]


def compute_crash_mask(store: DataStore, dates: pd.DatetimeIndex,
                       dd_thresh: float = -0.20,
                       high_weeks: int = 52,
                       post_trough_weeks: int = 26) -> tuple[pd.Series, list[dict]]:
    """WP8.3 crash-window rule on Fama-French Mkt-RF + RF daily total market return.

    A date lies in a crash window if the market cumulative wealth index is at
    least 20% below its running 52-week (252 trading day) high, extended 26
    weeks (130 trading days) past each episode's trough.
    """
    ff_tables = store.french("ff_daily")
    ff = next(iter(ff_tables.values())) / 100.0
    mkt_col = next(c for c in ff.columns if c.replace("-", "").replace(" ", "").lower().startswith("mkt"))
    rf_col = next(c for c in ff.columns if c.strip().lower() == "rf")
    mkt_total = (ff[mkt_col] + ff[rf_col]).dropna()
    wealth = (1.0 + mkt_total).cumprod()
    roll_high = wealth.rolling(high_weeks * 5, min_periods=20).max()
    dd = wealth / roll_high - 1.0
    in_dd = dd <= dd_thresh

    # Identify contiguous crash episodes and extend 26 weeks past each episode's trough
    crash_daily = pd.Series(False, index=wealth.index)
    episodes = []
    idx = wealth.index
    i = 0
    n = len(idx)
    while i < n:
        if not in_dd.iloc[i]:
            i += 1
            continue
        start_i = i
        # Continue episode until drawdown recovers above -10% or stays below threshold
        j = i
        trough_i = i
        trough_val = float(dd.iloc[i])
        while j < n and (in_dd.iloc[j] or (j - trough_i <= post_trough_weeks * 5)):
            if float(dd.iloc[j]) < trough_val:
                trough_val = float(dd.iloc[j])
                trough_i = j
            if not in_dd.iloc[j] and (j - trough_i >= post_trough_weeks * 5):
                break
            j += 1
        end_i = min(n - 1, max(j, trough_i + post_trough_weeks * 5))
        crash_daily.iloc[start_i: end_i + 1] = True
        episodes.append({
            "start": str(idx[start_i].date()),
            "trough": str(idx[trough_i].date()),
            "end": str(idx[end_i].date()),
            "min_drawdown": trough_val,
        })
        i = end_i + 1

    mask = crash_daily.reindex(dates, method="ffill").fillna(False)
    return mask, episodes


def fundamental_law_decomposition(
    cell_label: str,
    panel,
    bases: dict,
    a_fc: pd.DataFrame,
    f_fc: pd.DataFrame,
    live,
    ctrl,
    prm: BacktestParams,
) -> dict:
    """WP8.1 Grinold-Kahn / Clarke-de Silva-Thorley (2002) fundamental-law metrics:
      * forecast_ic (at forecast's own level)
      * posterior_ic (cross-sectional corr(mu_BL - Pi, realised asset returns) on all 30 assets)
      * transfer_coef (cross-sectional corr(w_live - w_ctrl, unconstrained optimal active weights))
      * breadth (effective DoF per rebalance * rebalances/yr)
      * predicted_ir = TC * posterior_IC * sqrt(BR) vs realised gross & net IR(VA).
    """
    base_cell = cell_label[0] if cell_label[0] in CELL_SPEC else cell_label
    spec = CELL_SPEC[base_cell]
    active_bases = {d: drop_market_factor(b) for d, b in bases.items()} if prm.drop_f1 else bases
    cal = panel.excess.index
    periods = 252.0 / float(prm.horizon)
    dates = live.returns_net.index

    post_ics, tcs = [], []
    q_hist = []
    pair_hist = []
    pending = []
    for dt in dates:
        basis = _basis_for(dt, active_bases)
        block = panel.excess.loc[:dt].tail(prm.cov_window).to_numpy()
        sigma = ewma_covariance(block, prm.cov_span, prm.horizon)
        w_mkt = panel.weights.loc[dt].to_numpy()
        pi = equilibrium_prior(sigma, w_mkt, prm.lam)
        p = build_p(spec["structure"], basis, panel.n_assets)
        q_neut = p @ pi

        src = a_fc if spec["target"] == "asset" else (f_fc.iloc[:, 1:] if prm.drop_f1 else f_fc)
        raw = src.loc[dt].to_numpy(dtype=float)
        q_raw = build_q(base_cell, raw, None, basis) if spec["target"] == "asset" else build_q(base_cell, None, raw, basis)
        if prm.center_on_pi:
            q_mean = np.mean(np.vstack(q_hist[-104:]), axis=0) if len(q_hist) >= 12 else np.zeros_like(q_raw)
            active_sig = q_raw - q_mean
            if prm.slope_shrink and len(pair_hist) >= 26:
                qf = np.vstack([a for a, _ in pair_hist[-104:]]).ravel()
                yf = np.vstack([b for _, b in pair_hist[-104:]]).ravel()
                vq = float(np.var(qf))
                slp = float(np.clip(np.cov(qf, yf, ddof=0)[0, 1] / vq, 0.0, 1.0)) if vq > 1e-14 else 0.0
                active_sig = slp * active_sig
            q = q_neut + active_sig
        else:
            q = q_raw
        q_hist.append(q_raw.copy())

        om = live.omega_path[dt]
        res = posterior(pi, sigma, prm.tau, p, q, om)
        mu_tilt = res.mu - pi

        pos = cal.get_loc(dt)
        if pos + prm.horizon >= len(cal):
            continue
        fut = panel.excess.iloc[pos + 1: pos + 1 + prm.horizon]
        realised_a = (1.0 + fut).prod().to_numpy() - 1.0

        # Mature pair_hist for causal slope_shrink matching run_cell
        pending.append((dt, q_raw.copy(), basis))
        still_p = []
        for d0, qr0, b0 in pending:
            p0 = cal.get_loc(d0)
            if p0 + prm.horizon > pos:
                still_p.append((d0, qr0, b0))
                continue
            f0 = panel.excess.iloc[p0 + 1: p0 + 1 + prm.horizon]
            tr0 = ((1.0 + b0.returns(f0)).prod().to_numpy() - 1.0
                   if spec["structure"] == "factor" else (1.0 + f0).prod().to_numpy() - 1.0)
            pair_hist.append((qr0, tr0))
        pending = still_p

        if np.std(mu_tilt) > 1e-12 and np.std(realised_a) > 1e-12:
            post_ics.append(float(np.corrcoef(mu_tilt, realised_a)[0, 1]))

        # Unconstrained active weight tilt vs realised active weights (live - ctrl)
        w_unc_active = np.linalg.solve(prm.lam * res.sigma_bl, mu_tilt)
        w_real_active = live.weights.loc[dt].to_numpy() - ctrl.weights.loc[dt].to_numpy()
        if np.std(w_unc_active) > 1e-12 and np.std(w_real_active) > 1e-12:
            tcs.append(float(np.corrcoef(w_real_active, w_unc_active)[0, 1]))

    va_net = value_added(live.returns_net, ctrl.returns_net)
    va_gross = value_added(live.returns_gross, ctrl.returns_gross)
    eff_dof = float(live.diagnostics["effective_dof"].mean())
    breadth = eff_dof * periods
    post_ic = float(np.mean(post_ics)) if post_ics else float("nan")
    tc = float(np.mean(tcs)) if tcs else float("nan")
    pred_ir = float(tc * post_ic * np.sqrt(max(breadth, 0.0))) if (np.isfinite(tc) and np.isfinite(post_ic)) else float("nan")

    return {
        "posterior_ic": post_ic,
        "transfer_coef": tc,
        "eff_dof": eff_dof,
        "breadth_yr": breadth,
        "predicted_ir": pred_ir,
        "realised_gross_ir": float(information_ratio(va_gross, periods=periods)),
        "realised_net_ir": float(information_ratio(va_net, periods=periods)),
        "n_valid_tc": int(len(tcs)),
    }


def get_window_forecast(panel, bases, model: str, target: str, horizon: int,
                        rebalances: pd.DatetimeIndex, window_name: str,
                        train_days: int, jepa_ckpt: Path, lstm_device: str = "cuda") -> dict:
    path = CACHE / f"v3_{window_name.lower()}_{model}_{target}_u30_k3_h{horizon}.pkl"
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)

    t0 = time.time()
    if model == "chronos_bolt_small":
        from run_v3_selection import _chronos_selection_forecasts
        out = _chronos_selection_forecasts(panel, bases, rebalances, horizon, target)
    else:
        om_min = max(6, min(26, int(round(130 / horizon))))
        om_win = max(12, min(52, int(round(260 / horizon))))
        prm = BacktestParams(horizon=horizon, omega_window=om_win, omega_minimum=om_min)
        dev = lstm_device if (lstm_device == "cpu" or torch.cuda.is_available()) else "cpu"
        cfg = TrainConfig(seeds=(0, 1, 2), embargo=horizon, device=dev)
        f_kw = {"checkpoint_path": jepa_ckpt} if model == "ts_jepa" else None
        out = generate_forecasts(
            panel, bases, model, target, prm, cfg, rebalances,
            train_days=train_days, progress=False, forecaster_kwargs=f_kw,
        )
        out["elapsed_s"] = time.time() - t0
    pd.to_pickle(out, path)
    print(f"  trained {path.name} in {out['elapsed_s']:.1f} s", flush=True)
    return out


def make_cell_params(freeze: dict, label: str, cost_bp: float | None = None) -> BacktestParams:
    h = int(freeze["horizon"])
    cb = float(freeze["cost_model"]["primary_bp"] if cost_bp is None else cost_bp)
    if label in ("A_star", "A_dof"):
        base = freeze["cells"]["A"]
        mc = freeze["matched_controls"][label]
        return BacktestParams(
            horizon=h, omega_window=int(freeze["omega_window"]),
            omega_minimum=int(freeze["omega_minimum"]),
            lam=float(freeze["lam"]), tau=float(freeze["tau"]),
            cap=float(freeze["cap"]), long_only=bool(freeze["long_only"]),
            cost_bp=cb,
            scale_omega_by_tau=bool(base["scale_omega_by_tau"]),
            center_on_pi=bool(base["center_on_pi"]),
            drop_f1=bool(base["drop_f1"]),
            slope_shrink=bool(base["slope_shrink"]),
            tc_hurdle_mult=float(mc["tc_hurdle_mult"]),
            omega_scale=float(mc["omega_scale"]),
        )
    cd = freeze["cells"][label]
    return BacktestParams(
        horizon=h, omega_window=int(freeze["omega_window"]),
        omega_minimum=int(freeze["omega_minimum"]),
        lam=float(freeze["lam"]), tau=float(freeze["tau"]),
        cap=float(freeze["cap"]), long_only=bool(freeze["long_only"]),
        cost_bp=cb,
        scale_omega_by_tau=bool(cd["scale_omega_by_tau"]),
        center_on_pi=bool(cd["center_on_pi"]),
        drop_f1=bool(cd["drop_f1"]),
        slope_shrink=bool(cd["slope_shrink"]),
        tc_hurdle_mult=float(cd["tc_hurdle_mult"]),
        omega_scale=float(cd.get("omega_scale", 1.0)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=("BACKWARD", "FORWARD", "RETEST"), required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--skip-secondary", action="store_true")
    args = parser.parse_args()

    ok, info = freeze_is_valid()
    if not ok:
        raise SystemExit(f"REFUSED: Freeze is not valid ({info}). Complete WP4 first.")

    freeze = yaml.safe_load(FREEZE_PATH.read_text())
    win_name = args.window
    w_start, w_end = freeze["windows"][win_name]["start"], freeze["windows"][win_name]["end"]
    h = int(freeze["horizon"])
    periods = 252.0 / float(h)
    primary = freeze["primary_forecaster"]
    train_days = int(freeze["training_window_rule"]["train_days"])

    print(f"\n================ WP5 CONFIRMATORY RUN: {win_name} ({w_start}..{w_end}) ================", flush=True)
    print(f"  Primary forecaster: {primary} | horizon: h={h} | train_days={train_days} | freeze={info[:12]}", flush=True)

    # Load data starting 10+ years before window start (1955-01-03 for BACKWARD)
    data_start = "1955-01-03" if win_name == "BACKWARD" else "1998-01-02"
    store = DataStore(RAW, data_start, w_end)
    panel = store.panel(30)
    cal = panel.excess.index

    # Quarterly bases starting at quarter-end just before window start
    retrain_start = pd.Timestamp(w_start) - pd.DateOffset(months=4)
    retrain = quarter_ends(cal, retrain_start, pd.Timestamp(w_end))
    bases = build_bases(panel, retrain, int(freeze["k_factors"]), 504)
    rebalances = rebalance_dates(cal, pd.Timestamp(w_start), pd.Timestamp(w_end), h)

    jepa_ckpt = CACHE / "ts_jepa_pre2000_u30.pt"
    a_out = get_window_forecast(panel, bases, primary, "asset", h, rebalances, win_name, train_days, jepa_ckpt)
    f_out = get_window_forecast(panel, bases, primary, "factor", h, rebalances, win_name, train_days, jepa_ckpt)

    # ---- Forecast-level tests (H0-F)
    fc_tests = {}
    for tgt, out in (("asset", a_out), ("factor", f_out)):
        idx = out["forecast"].index.intersection(out["realised"].dropna().index)
        idx = idx[(idx >= pd.Timestamp(w_start)) & (idx <= pd.Timestamp(w_end))]
        fc, rl = out["forecast"].loc[idx], out["realised"].loc[idx]
        cw = clark_west(fc, rl, lag=max(1, min(4, len(idx) // 10)))
        dg = forecast_diagnostics(fc, rl)
        fc_tests[tgt] = {
            "oos_r2_pct": 100.0 * out_of_sample_r2(fc, rl),
            "cw_t_clustered": cw["statistic"],
            "cw_p_clustered": cw["p_value"],
            "cw_t_pooled_invalid": cw["statistic_pooled_invalid"],
            "se_inflation": cw["inflation"],
            "ic": dg["ic"], "slope": dg["slope"], "hit_rate": dg["hit_rate"],
            "n_dates": cw["n_dates"],
        }
        print(f"  H0-F {tgt:6s}: R2={fc_tests[tgt]['oos_r2_pct']:+.3f}% CW_t={cw['statistic']:.3f} "
              f"(p={cw['p_value']:.4f}) IC={dg['ic']:.4f} slope={dg['slope']:.3f}", flush=True)

    # Diebold-Mariano on shared targets (A vs D on assets; C vs B on factors)
    c_rows, d_rows = {}, {}
    for dt in a_out["forecast"].index:
        b = _basis_for(dt, bases)
        c_rows[dt] = pd.Series(b.loadings @ a_out["forecast"].loc[dt].to_numpy(), index=["F1", "F2", "F3"])
    for dt in f_out["forecast"].index:
        b = _basis_for(dt, bases)
        d_rows[dt] = pd.Series(b.pseudo_inverse() @ f_out["forecast"].loc[dt].to_numpy(), index=panel.excess.columns)
    c_fc_df = pd.DataFrame(c_rows).T.sort_index()
    d_fc_df = pd.DataFrame(d_rows).T.sort_index()
    dm_tests = {
        "assets_A_vs_D": diebold_mariano(a_out["forecast"], d_fc_df, a_out["realised"]),
        "factors_C_vs_B": diebold_mariano(c_fc_df, f_out["forecast"], f_out["realised"]),
    }

    # ---- Portfolio cells: A, B, C, D, A_star, A_dof
    t0, t1 = pd.Timestamp(w_start), pd.Timestamp(w_end)
    all_labels = ("A", "B", "C", "D", "A_star", "A_dof")
    cell_params = {lbl: make_cell_params(freeze, lbl) for lbl in all_labels}
    live_map, ctrl_map, va_map, cell_summary, fl_decomp = {}, {}, {}, {}, {}

    for lbl in all_labels:
        base_c = lbl[0] if lbl[0] in CELL_SPEC else lbl
        spec = CELL_SPEC[base_c]
        prm = cell_params[lbl]
        use_nat = (primary == "sys1_dist") and (not prm.scale_omega_by_tau)
        a_in = a_out["forecast"] if spec["target"] == "asset" else None
        f_in = f_out["forecast"] if spec["target"] == "factor" else None
        live = run_cell(
            base_c, panel, bases, a_in, f_in, prm, t0, t1, neutral=False,
            native_omega_asset=a_out.get("variance") if (use_nat and spec["target"] == "asset") else None,
            native_omega_factor=f_out.get("variance") if (use_nat and spec["target"] == "factor") else None,
        )
        ctrl = run_cell(
            base_c, panel, bases, a_in, f_in, prm, t0, t1, neutral=True,
            omega_override=live.omega_path,
        )
        va_net = value_added(live.returns_net, ctrl.returns_net)
        va_gross = value_added(live.returns_gross, ctrl.returns_gross)
        live_map[lbl], ctrl_map[lbl], va_map[lbl] = live, ctrl, va_net

        va_frame = pd.DataFrame({
            "va_net": va_net, "va_gross": va_gross,
            "live_net": live.returns_net.reindex(va_net.index),
            "ctrl_net": ctrl.returns_net.reindex(va_net.index),
            "turnover": live.turnover.reindex(va_net.index),
            "ctrl_turnover": ctrl.turnover.reindex(va_net.index),
            "costs": live.costs.reindex(va_net.index),
        })
        s_live = annualised(live.returns_net, periods=periods)
        s_ctrl = annualised(ctrl.returns_net, periods=periods)
        ir_net = information_ratio(va_net, periods=periods)
        ir_gross = information_ratio(va_gross, periods=periods)
        b_ir = bootstrap_ir(va_net, n_boot=10000, seed=0, periods=periods)

        meta = {
            "family": f"v3_confirm_{win_name.lower()}", "window": win_name,
            "forecaster": primary, "horizon": h, "universe": 30, "k_factors": 3,
            "factor_basis": "pca_drop_f1" if prm.drop_f1 else "pca_full",
            "scale_omega_by_tau": prm.scale_omega_by_tau, "center_on_pi": prm.center_on_pi,
            "drop_f1": prm.drop_f1, "slope_shrink": prm.slope_shrink,
            "tc_hurdle_mult": prm.tc_hurdle_mult, "cost_bp": prm.cost_bp,
            "omega_scale": prm.omega_scale, "long_only": prm.long_only,
            "seed": 0, "cell": lbl, "is_control": False,
        }
        metrics = {
            "ir_va": float(ir_net), "ir_gross": float(ir_gross),
            "va_bps_yr": float(va_net.mean() * periods * 1e4),
            "gross_va_bps_yr": float(va_gross.mean() * periods * 1e4),
            "net_sharpe": float(s_live["sharpe"]), "ctrl_sharpe": float(s_ctrl["sharpe"]),
            "mean_turnover": float(live.turnover.mean()), "ctrl_turnover": float(ctrl.turnover.mean()),
            "trading_weeks": int((live.turnover > 1e-4).sum()),
            "eff_dof": float(live.diagnostics["effective_dof"].mean()),
            "n_periods": int(len(va_net)),
        }
        rec = record_backtest_run(meta, va_frame, metrics)
        by_yr = {int(k): float(v) for k, v in (va_net.groupby(va_net.index.year).sum() * 1e4).items()}

        # WP6.3 concentration statistics
        v_clean = va_net.dropna()
        tot_bps = float(v_clean.sum() * 1e4)
        k1 = max(1, int(np.ceil(0.01 * len(v_clean))))
        k5 = max(1, int(np.ceil(0.05 * len(v_clean))))
        sv = np.sort(v_clean.to_numpy())[::-1]
        top1_bps, top5_bps = float(sv[:k1].sum() * 1e4), float(sv[:k5].sum() * 1e4)
        ex2020_ir = (float(information_ratio(v_clean[v_clean.index.year != 2020], periods=periods))
                     if (v_clean.index.year == 2020).any() and (v_clean.index.year != 2020).sum() >= 5
                     else float("nan"))

        cell_summary[lbl] = {
            "spec_id": rec["spec_id"],
            **metrics,
            "bootstrap_ir": b_ir,
            "va_by_year_bps": by_yr,
            "concentration": {
                "total_va_bps": tot_bps,
                "top_1pct_va_bps": top1_bps,
                "top_5pct_va_bps": top5_bps,
                "top_1pct_share": (top1_bps / tot_bps) if abs(tot_bps) > 1e-6 else float("nan"),
                "top_5pct_share": (top5_bps / tot_bps) if abs(tot_bps) > 1e-6 else float("nan"),
                "ir_va_ex_2020": ex2020_ir,
            },
        }
        fl_entry = fundamental_law_decomposition(
            lbl, panel, bases, a_out["forecast"], f_out["forecast"], live, ctrl, prm
        )
        fl_entry["forecast_ic"] = fc_tests[spec["target"]]["ic"]
        fl_decomp[lbl] = fl_entry
        print(f"  Cell {lbl:6s}: Shp={s_live['sharpe']:.3f} (ctrl={s_ctrl['sharpe']:.3f}) | "
              f"IR(VA)={ir_net:+.3f} [{b_ir['ci_low']:+.3f}, {b_ir['ci_high']:+.3f}] | "
              f"VA={metrics['va_bps_yr']:+.1f} bps/yr | turn={metrics['mean_turnover']:.4f} | "
              f"trades={metrics['trading_weeks']}/{metrics['n_periods']} | dof={metrics['eff_dof']:.3f}",
              flush=True)

    # ---- Bootstrap contrasts
    contrasts_boot = {
        "delta_ir_BA": bootstrap_delta_ir(va_map["A"], va_map["B"], n_boot=10000, seed=0, periods=periods),
        "delta_ir_BAstar": bootstrap_delta_ir(va_map["A_star"], va_map["B"], n_boot=10000, seed=0, periods=periods),
        "delta_ir_BAdof": bootstrap_delta_ir(va_map["A_dof"], va_map["B"], n_boot=10000, seed=0, periods=periods),
    }
    print(f"  Boot dIR(B-A)  = {contrasts_boot['delta_ir_BA']['delta_ir']:+.3f} "
          f"[{contrasts_boot['delta_ir_BA']['ci_low']:+.3f}, {contrasts_boot['delta_ir_BA']['ci_high']:+.3f}] "
          f"p={contrasts_boot['delta_ir_BA']['p_value']:.4f} (block={contrasts_boot['delta_ir_BA']['mean_block']:.2f})")
    print(f"  Boot dIR(B-A*) = {contrasts_boot['delta_ir_BAstar']['delta_ir']:+.3f} "
          f"[{contrasts_boot['delta_ir_BAstar']['ci_low']:+.3f}, {contrasts_boot['delta_ir_BAstar']['ci_high']:+.3f}] "
          f"p={contrasts_boot['delta_ir_BAstar']['p_value']:.4f}")

    # ---- Placebo enumeration (skip only if window is too short for min_shift, e.g. 21m FORWARD)
    placebo_summary = {}
    n_fc_obs = len(a_out["forecast"].index.intersection(f_out["forecast"].index))
    min_sh = 26 if h <= 5 else (6 if h <= 21 else 2)
    if n_fc_obs > 2 * min_sh + 2:
        step = int(freeze["placebo_design"]["backward_step"] if win_name == "BACKWARD"
                   else freeze["placebo_design"]["other_windows_step"])
        t_pl = time.time()
        pl_params = {k: cell_params[k] for k in ("A", "B", "A_star")}
        obs_pl, draws_pl = run_placebo_enumeration(
            panel, bases, a_out["forecast"], f_out["forecast"], pl_params,
            t0, t1, step=step, n_jobs=args.jobs,
            native_omega_asset=a_out.get("variance") if (primary == "sys1_dist") else None,
            native_omega_factor=f_out.get("variance") if (primary == "sys1_dist") else None,
            contrasts=(("delta_ir_BA", "B", "A"), ("delta_ir_BAstar", "B", "A_star")),
        )
        draws_pl.to_csv(V3_DIR / f"placebo_{win_name}.csv", index=False)
        for stat in ("delta_ir_BA", "delta_ir_BAstar", "ir_va_A", "ir_va_B", "ir_va_A_star"):
            placebo_summary[stat] = summarise_placebo(float(obs_pl[stat]), draws_pl[stat])
        print(f"  Placebo ({len(draws_pl)} shifts, {(time.time()-t_pl)/60:.1f} min): "
              f"dIR(B-A) pct={placebo_summary['delta_ir_BA']['percentile']:.1f}% "
              f"(p={placebo_summary['delta_ir_BA']['empirical_p']:.4f}, mean={placebo_summary['delta_ir_BA']['mean']:+.3f}) | "
              f"dIR(B-A*) pct={placebo_summary['delta_ir_BAstar']['percentile']:.1f}% "
              f"(p={placebo_summary['delta_ir_BAstar']['empirical_p']:.4f})", flush=True)
    else:
        print(f"  Placebo skipped for {win_name}: only {n_fc_obs} periods (< {2*min_sh+2} required).", flush=True)

    # ---- Robustness diagnostics: leave-one-year-out, sub-periods, crash-window exclusion (WP8.3)
    va_a, va_b = va_map["A"], va_map["B"]
    common_idx = va_a.index.intersection(va_b.index)
    va_a, va_b = va_a.loc[common_idx], va_b.loc[common_idx]

    loyo = {}
    for yr in sorted(common_idx.year.unique()):
        m = common_idx.year != yr
        if m.sum() >= 5:
            loyo[int(yr)] = float(
                information_ratio(va_b[m], periods=periods) - information_ratio(va_a[m], periods=periods)
            )

    subperiods = {}
    if win_name == "BACKWARD":
        for sp in freeze["backward_subperiods"]:
            s0, s1 = pd.Timestamp(sp["start"]), pd.Timestamp(sp["end"])
            m = (common_idx >= s0) & (common_idx <= s1)
            ir_a_sp = information_ratio(va_a[m], periods=periods)
            ir_b_sp = information_ratio(va_b[m], periods=periods)
            subperiods[sp["name"]] = {
                "ir_va_A": float(ir_a_sp), "ir_va_B": float(ir_b_sp),
                "delta_ir_BA": float(ir_b_sp - ir_a_sp), "n_periods": int(m.sum()),
            }

    crash_mask, crash_episodes = compute_crash_mask(store, common_idx)
    non_crash = ~crash_mask
    eps_in_win = []
    for ep in crash_episodes:
        ep_s, ep_e = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
        if ep_e >= t0 and ep_s <= t1:
            ep_rec = dict(ep)
            ep_m = (common_idx >= ep_s) & (common_idx <= ep_e)
            ep_rec["n_periods"] = int(ep_m.sum())
            ep_rec["va_bps_by_cell"] = {
                lbl: float(va_map[lbl].reindex(common_idx)[ep_m].sum() * 1e4)
                for lbl in all_labels
            }
            eps_in_win.append(ep_rec)

    crash_stats = {
        "n_crash_periods": int(crash_mask.sum()),
        "n_non_crash_periods": int(non_crash.sum()),
        "ir_va_A_ex_crash": float(information_ratio(va_a[non_crash], periods=periods)) if non_crash.sum() >= 5 else float("nan"),
        "ir_va_B_ex_crash": float(information_ratio(va_b[non_crash], periods=periods)) if non_crash.sum() >= 5 else float("nan"),
        "delta_ir_BA_ex_crash": float(
            information_ratio(va_b[non_crash], periods=periods) - information_ratio(va_a[non_crash], periods=periods)
        ) if non_crash.sum() >= 5 else float("nan"),
        "va_A_in_crash_bps": float(va_a[crash_mask].sum() * 1e4),
        "va_B_in_crash_bps": float(va_b[crash_mask].sum() * 1e4),
        "va_by_cell_in_crash_bps": {
            lbl: float(va_map[lbl].reindex(common_idx)[crash_mask].sum() * 1e4)
            for lbl in all_labels
        },
        "episodes_in_window": eps_in_win,
    }

    # ---- BACKWARD cost sensitivity (25 bp & 50 bp per WP4)
    cost_sens = {}
    if win_name == "BACKWARD":
        for cb in freeze["cost_model"]["backward_sensitivity_bp"]:
            va_s = {}
            for c in ("A", "B", "A_star"):
                base_c = c[0]
                prm_c = make_cell_params(freeze, c, cost_bp=float(cb))
                use_nat_c = (primary == "sys1_dist") and (not prm_c.scale_omega_by_tau)
                live_c = run_cell(base_c, panel, bases, a_out["forecast"] if base_c == "A" else None,
                                  f_out["forecast"] if base_c == "B" else None, prm_c, t0, t1, neutral=False,
                                  native_omega_asset=a_out.get("variance") if (use_nat_c and base_c == "A") else None,
                                  native_omega_factor=f_out.get("variance") if (use_nat_c and base_c == "B") else None)
                ctrl_c = run_cell(base_c, panel, bases, a_out["forecast"] if base_c == "A" else None,
                                  f_out["forecast"] if base_c == "B" else None, prm_c, t0, t1, neutral=True,
                                  omega_override=live_c.omega_path)
                va_c = value_added(live_c.returns_net, ctrl_c.returns_net)
                va_s[c] = va_c
                record_backtest_run(
                    {
                        "family": "v3_backward_cost_sens", "window": win_name,
                        "forecaster": primary, "horizon": h, "universe": 30, "k_factors": 3,
                        "factor_basis": "pca_drop_f1" if prm_c.drop_f1 else "pca_full",
                        "scale_omega_by_tau": prm_c.scale_omega_by_tau, "center_on_pi": prm_c.center_on_pi,
                        "drop_f1": prm_c.drop_f1, "slope_shrink": prm_c.slope_shrink,
                        "tc_hurdle_mult": prm_c.tc_hurdle_mult, "cost_bp": float(cb),
                        "omega_scale": prm_c.omega_scale, "long_only": prm_c.long_only,
                        "seed": 0, "cell": c, "is_control": False,
                    },
                    pd.DataFrame({"va_net": va_c}),
                    {
                        "ir_va": float(information_ratio(va_c, periods=periods)),
                        "ir_gross": float(information_ratio(value_added(live_c.returns_gross, ctrl_c.returns_gross), periods=periods)),
                        "va_bps_yr": float(va_c.mean() * periods * 1e4),
                        "gross_va_bps_yr": float(value_added(live_c.returns_gross, ctrl_c.returns_gross).mean() * periods * 1e4),
                        "net_sharpe": float(annualised(live_c.returns_net, periods=periods)["sharpe"]),
                        "ctrl_sharpe": float(annualised(ctrl_c.returns_net, periods=periods)["sharpe"]),
                        "mean_turnover": float(live_c.turnover.mean()),
                        "ctrl_turnover": float(ctrl_c.turnover.mean()),
                        "trading_weeks": int((live_c.turnover > 1e-4).sum()),
                        "eff_dof": float(live_c.diagnostics["effective_dof"].mean()),
                        "n_periods": int(len(va_c)),
                    },
                )
            cost_sens[f"{int(cb)}bp"] = {
                "ir_va_A": float(information_ratio(va_s["A"], periods=periods)),
                "ir_va_B": float(information_ratio(va_s["B"], periods=periods)),
                "ir_va_A_star": float(information_ratio(va_s["A_star"], periods=periods)),
                "delta_ir_BA": float(information_ratio(va_s["B"], periods=periods) - information_ratio(va_s["A"], periods=periods)),
            }

    # ---- Secondary forecasters per D2 (all non-primary models)
    secondary_results = {}
    if not args.skip_secondary:
        all_mods = freeze["forecaster_sets"]["core"] + freeze["forecaster_sets"]["secondary"]
        for m in all_mods:
            if m == primary:
                continue
            sa = get_window_forecast(panel, bases, m, "asset", h, rebalances, win_name, train_days, jepa_ckpt)
            sf = get_window_forecast(panel, bases, m, "factor", h, rebalances, win_name, train_days, jepa_ckpt)
            s_va = {}
            s_fc = {}
            for tgt, out in (("asset", sa), ("factor", sf)):
                idx_s = out["forecast"].index.intersection(out["realised"].dropna().index)
                idx_s = idx_s[(idx_s >= t0) & (idx_s <= t1)]
                cw_s = clark_west(out["forecast"].loc[idx_s], out["realised"].loc[idx_s], lag=max(1, min(4, len(idx_s)//10)))
                s_fc[tgt] = {
                    "oos_r2_pct": 100.0 * out_of_sample_r2(out["forecast"].loc[idx_s], out["realised"].loc[idx_s]),
                    "cw_t_clustered": cw_s["statistic"], "cw_p_clustered": cw_s["p_value"],
                    "ic": forecast_diagnostics(out["forecast"].loc[idx_s], out["realised"].loc[idx_s])["ic"],
                }
            for c in ("A", "B"):
                prm_s = cell_params[c]
                use_nat_s = (m == "sys1_dist") and (not prm_s.scale_omega_by_tau)
                lv = run_cell(c, panel, bases, sa["forecast"] if c == "A" else None,
                              sf["forecast"] if c == "B" else None, prm_s, t0, t1, neutral=False,
                              native_omega_asset=sa.get("variance") if (use_nat_s and c == "A") else None,
                              native_omega_factor=sf.get("variance") if (use_nat_s and c == "B") else None)
                ct = run_cell(c, panel, bases, sa["forecast"] if c == "A" else None,
                              sf["forecast"] if c == "B" else None, prm_s, t0, t1, neutral=True,
                              omega_override=lv.omega_path)
                va_c = value_added(lv.returns_net, ct.returns_net)
                s_va[c] = va_c
                record_backtest_run(
                    {
                        "family": f"v3_secondary_{win_name.lower()}", "window": win_name,
                        "forecaster": m, "horizon": h, "universe": 30, "k_factors": 3,
                        "factor_basis": "pca_drop_f1" if prm_s.drop_f1 else "pca_full",
                        "scale_omega_by_tau": prm_s.scale_omega_by_tau, "center_on_pi": prm_s.center_on_pi,
                        "drop_f1": prm_s.drop_f1, "slope_shrink": prm_s.slope_shrink,
                        "tc_hurdle_mult": prm_s.tc_hurdle_mult, "cost_bp": prm_s.cost_bp,
                        "omega_scale": prm_s.omega_scale, "long_only": prm_s.long_only,
                        "seed": 0, "cell": c, "is_control": False,
                    },
                    pd.DataFrame({"va_net": va_c}),
                    {
                        "ir_va": float(information_ratio(va_c, periods=periods)),
                        "ir_gross": float(information_ratio(value_added(lv.returns_gross, ct.returns_gross), periods=periods)),
                        "va_bps_yr": float(va_c.mean() * periods * 1e4),
                        "gross_va_bps_yr": float(value_added(lv.returns_gross, ct.returns_gross).mean() * periods * 1e4),
                        "net_sharpe": float(annualised(lv.returns_net, periods=periods)["sharpe"]),
                        "ctrl_sharpe": float(annualised(ct.returns_net, periods=periods)["sharpe"]),
                        "mean_turnover": float(lv.turnover.mean()),
                        "ctrl_turnover": float(ct.turnover.mean()),
                        "trading_weeks": int((lv.turnover > 1e-4).sum()),
                        "eff_dof": float(lv.diagnostics["effective_dof"].mean()),
                        "n_periods": int(len(va_c)),
                    },
                )
            b_sec = bootstrap_delta_ir(s_va["A"], s_va["B"], n_boot=10000, seed=0, periods=periods)
            secondary_results[m] = {
                "excluded_from_backward_claims": m in freeze["forecaster_sets"]["backward_excluded_from_claims"],
                "forecast": s_fc,
                "ir_va_A": float(information_ratio(s_va["A"], periods=periods)),
                "ir_va_B": float(information_ratio(s_va["B"], periods=periods)),
                "delta_ir_BA": b_sec["delta_ir"],
                "ci_low": b_sec["ci_low"], "ci_high": b_sec["ci_high"], "p_value": b_sec["p_value"],
            }

    payload = {
        "window": win_name,
        "start": w_start, "end": w_end,
        "primary_forecaster": primary,
        "horizon": h,
        "freeze_sha256": info,
        "forecast_tests": fc_tests,
        "diebold_mariano": dm_tests,
        "cells": cell_summary,
        "contrasts_bootstrap": contrasts_boot,
        "placebo": placebo_summary,
        "leave_one_year_out_delta_ir": loyo,
        "subperiods": subperiods,
        "crash_analysis": crash_stats,
        "fundamental_law": fl_decomp,
        "cost_sensitivity": cost_sens,
        "secondary_forecasters": secondary_results,
    }
    out_path = V3_DIR / f"confirm_{win_name}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved confirmatory payload -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
