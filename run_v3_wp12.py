"""WP12: Post-review exploratory diagnosis and robustness checks (freeze unchanged).

Implements WP12.1-WP12.5 of V3_REVISION_PLAN.md from cached forecasts on
BACKWARD (1965-1999) and RETEST (2010-2024):
  * WP12.1: Cross-sectional asset IC (per-quarter across 30 industries),
    per-factor R^2 (F1 market vs. F2 and F3 vs. zero and causal historical mean),
    and decomposition of realised VA into beta-timing vs. beta-neutral residual.
  * WP12.2: Corrected fundamental-law breadth (K*4 = 12 for 3 orthogonal factors;
    effective correlation rank N_eff*4 for 30 industries) with posterior effective
    DoF reported separately as shrinkage intensity.
  * WP12.3: Causal expanding historical-mean benchmark (Welch & Goyal 2008;
    Campbell & Thompson 2008) with date-clustered Clark-West tests across all
    7 forecasters on BACKWARD and RETEST.
  * WP12.4: Matched-centring robustness pairs (Cells A & B sharing identical
    pipeline flags, both centered and both uncentered), plus circular-shift
    placebos for the matched-centered pair.
  * WP12.5: Ex-post turnover-matched control A*_expost bisected separately on
    BACKWARD and RETEST, with stationary bootstrap and circular-shift placebos.

All new backtest runs are logged to ``results/v3/spec_registry.csv`` + VA
parquets; ``config/v3_freeze.yaml`` is never modified.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from run_v3_confirm import make_cell_params
from src.backtest import BacktestParams, build_bases, quarter_ends, run_cell
from src.black_litterman import ewma_covariance
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_delta_ir, bootstrap_ir,
                            clark_west, information_ratio, out_of_sample_r2,
                            value_added)
from src.placebo import run_placebo_enumeration, summarise_placebo
from src.registry import record_backtest_run
from src.sample_lock import freeze_is_valid
from src.views import CELL_SPEC

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
FREEZE_PATH = ROOT / "config" / "v3_freeze.yaml"


def clark_west_vs_benchmark(forecast: pd.DataFrame, benchmark: pd.DataFrame,
                            realised: pd.DataFrame, lag: int = 4) -> dict:
    """Date-clustered Clark-West (2007) test comparing ``forecast`` against an
    arbitrary causal ``benchmark`` (e.g., expanding historical mean)."""
    idx = forecast.index.intersection(benchmark.index).intersection(realised.dropna().index)
    f = forecast.loc[idx].to_numpy(dtype=float)
    b = benchmark.loc[idx].to_numpy(dtype=float)
    y = realised.loc[idx].to_numpy(dtype=float)

    # CW loss differential: (y - b)^2 - [(y - f)^2 - (f - b)^2]
    d = (y - b) ** 2 - ((y - f) ** 2 - (f - b) ** 2)
    d_bar = np.nanmean(d, axis=1)
    d_bar = d_bar[np.isfinite(d_bar)]
    T = len(d_bar)
    if T < 6:
        return {"statistic": float("nan"), "p_value": float("nan"), "n_dates": T}
    mean_d = float(np.mean(d_bar))
    centered = d_bar - mean_d
    # Newey-West long-run variance
    gamma0 = float(np.dot(centered, centered) / T)
    lrv = gamma0
    max_lag = min(lag, T - 2)
    for l in range(1, max_lag + 1):
        w = 1.0 - l / (max_lag + 1.0)
        cov = float(np.dot(centered[l:], centered[:-l]) / T)
        lrv += 2.0 * w * cov
    se = np.sqrt(max(lrv, 1e-18) / T)
    t_stat = float(mean_d / se) if se > 0 else float("nan")
    p_val = float(1.0 - stats.norm.cdf(t_stat)) if np.isfinite(t_stat) else float("nan")
    return {"statistic": t_stat, "p_value": p_val, "n_dates": int(T)}


def r2_vs_benchmark(forecast: pd.DataFrame, benchmark: pd.DataFrame,
                    realised: pd.DataFrame) -> float:
    idx = forecast.index.intersection(benchmark.index).intersection(realised.dropna().index)
    f = forecast.loc[idx].to_numpy(dtype=float)
    b = benchmark.loc[idx].to_numpy(dtype=float)
    y = realised.loc[idx].to_numpy(dtype=float)
    mse_f = float(np.nanmean((y - f) ** 2))
    mse_b = float(np.nanmean((y - b) ** 2))
    return 100.0 * (1.0 - mse_f / mse_b) if mse_b > 0 else float("nan")


def build_causal_hist_mean_benchmark(panel, bases, rebalances: pd.DatetimeIndex,
                                     horizon: int, target: str) -> pd.DataFrame:
    """Welch-Goyal (2008) causal expanding historical average of non-overlapping
    h-day excess returns observed strictly prior to each rebalance date t."""
    cal = panel.excess.index
    cols = list(panel.excess.columns) if target == "asset" else ["F1", "F2", "F3"]
    rows = {}
    for dt in rebalances:
        pos = cal.get_loc(dt)
        # Strictly causal daily excess returns up to dt (last realised h-day block ends at dt)
        hist_daily = panel.excess.iloc[: pos + 1]
        if target == "factor":
            keys = [d for d in sorted(bases) if d <= dt]
            basis = bases[keys[-1]]
            hist_ser = basis.returns(hist_daily)
        else:
            hist_ser = hist_daily
        # Compute compound h-day rolling return blocks strictly before dt (non-overlapping backward)
        arr = hist_ser.to_numpy(dtype=float)
        n = len(arr)
        n_blocks = n // horizon
        if n_blocks >= 2:
            tail = arr[n - n_blocks * horizon:]
            blocks = tail.reshape(n_blocks, horizon, -1)
            comp = np.prod(1.0 + blocks, axis=1) - 1.0
            mu = np.mean(comp, axis=0)
        else:
            mu = np.zeros(arr.shape[1], dtype=float)
        rows[dt] = pd.Series(mu, index=cols)
    return pd.DataFrame(rows).T.sort_index()


def cross_sectional_ic(forecast: pd.DataFrame, realised: pd.DataFrame) -> dict:
    """Per-date cross-sectional correlation across all 30 industries."""
    idx = forecast.index.intersection(realised.dropna().index)
    ics = []
    for dt in idx:
        f = forecast.loc[dt].to_numpy(dtype=float)
        y = realised.loc[dt].to_numpy(dtype=float)
        if np.std(f) > 1e-12 and np.std(y) > 1e-12:
            ics.append(float(np.corrcoef(f, y)[0, 1]))
    arr = np.asarray(ics, dtype=float)
    n = len(arr)
    mean_ic = float(np.mean(arr)) if n > 0 else float("nan")
    sd_ic = float(np.std(arr, ddof=1)) if n > 1 else float("nan")
    t_stat = float(mean_ic / (sd_ic / np.sqrt(n))) if (n > 1 and sd_ic > 0) else float("nan")
    p_two = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=n - 1))) if np.isfinite(t_stat) else float("nan")
    return {"mean": mean_ic, "sd": sd_ic, "t_stat": t_stat, "p_two": p_two, "n_dates": int(n)}


def beta_timing_decomposition(panel, mkt_rf: pd.Series, live, ctrl,
                              horizon: int) -> dict:
    """Decompose realised VA into market beta-timing vs. beta-neutral cross-sectional residual."""
    cal = panel.excess.index
    periods = 252.0 / float(horizon)
    va_net = value_added(live.returns_net, ctrl.returns_net)
    va_gross = value_added(live.returns_gross, ctrl.returns_gross)
    dates = va_net.index

    mkt_aligned = mkt_rf.reindex(cal).fillna(0.0)
    beta_va_rows, resid_gross_rows, resid_net_rows, dbeta_rows = {}, {}, {}, {}

    for dt in dates:
        pos = cal.get_loc(dt)
        if pos + horizon >= len(cal):
            continue
        # Trailing 252-day rolling OLS betas of each industry on Mkt-RF strictly up to dt
        win_ex = panel.excess.iloc[max(0, pos - 251): pos + 1].to_numpy(dtype=float)
        win_mk = mkt_aligned.iloc[max(0, pos - 251): pos + 1].to_numpy(dtype=float)
        vm = float(np.var(win_mk))
        if vm > 1e-14:
            mk_c = win_mk - np.mean(win_mk)
            ex_c = win_ex - np.mean(win_ex, axis=0)
            betas = (mk_c @ ex_c) / (len(mk_c) * vm)
        else:
            betas = np.ones(panel.n_assets, dtype=float)

        w_act = live.weights.loc[dt].to_numpy(dtype=float) - ctrl.weights.loc[dt].to_numpy(dtype=float)
        dbeta = float(w_act @ betas)
        fut_mk = float(np.prod(1.0 + mkt_aligned.iloc[pos + 1: pos + 1 + horizon].to_numpy(dtype=float)) - 1.0)
        b_va = dbeta * fut_mk

        dbeta_rows[dt] = dbeta
        beta_va_rows[dt] = b_va
        resid_gross_rows[dt] = float(va_gross.loc[dt]) - b_va
        resid_net_rows[dt] = float(va_net.loc[dt]) - b_va

    s_beta = pd.Series(beta_va_rows)
    s_rg = pd.Series(resid_gross_rows)
    s_rn = pd.Series(resid_net_rows)
    s_db = pd.Series(dbeta_rows)

    return {
        "mean_active_beta": float(s_db.mean()),
        "mean_abs_active_beta": float(s_db.abs().mean()),
        "beta_timing_bps_yr": float(s_beta.mean() * periods * 1e4),
        "beta_timing_ir": float(information_ratio(s_beta, periods=periods)),
        "resid_gross_bps_yr": float(s_rg.mean() * periods * 1e4),
        "resid_gross_ir": float(information_ratio(s_rg, periods=periods)),
        "resid_net_bps_yr": float(s_rn.mean() * periods * 1e4),
        "resid_net_ir": float(information_ratio(s_rn, periods=periods)),
        "total_gross_bps_yr": float(va_gross.reindex(s_beta.index).mean() * periods * 1e4),
        "total_net_bps_yr": float(va_net.reindex(s_beta.index).mean() * periods * 1e4),
        "total_net_ir": float(information_ratio(va_net.reindex(s_beta.index), periods=periods)),
        "var_share_beta": float(s_beta.var() / max(va_gross.reindex(s_beta.index).var(), 1e-18)),
    }


def effective_correlation_rank(panel, dates: pd.DatetimeIndex, prm: BacktestParams) -> float:
    """Average effective rank (participation ratio) of the 30-industry EWMA
    correlation matrix: N_eff = (sum lambda_i)^2 / sum(lambda_i^2)."""
    ranks = []
    for dt in dates:
        block = panel.excess.loc[:dt].tail(prm.cov_window).to_numpy(dtype=float)
        sig = ewma_covariance(block, prm.cov_span, prm.horizon)
        sd = np.sqrt(np.maximum(np.diag(sig), 1e-18))
        corr = sig / np.outer(sd, sd)
        eigs = np.linalg.eigvalsh(corr)
        eigs = np.maximum(eigs, 0.0)
        ranks.append(float((np.sum(eigs) ** 2) / np.sum(eigs ** 2)))
    return float(np.mean(ranks))


def _record_and_summarise(family: str, win_name: str, label: str, cell_struct: str,
                          prm: BacktestParams, live, ctrl, periods: float) -> tuple[pd.Series, dict]:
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
    rec = record_backtest_run(
        {
            "family": family, "window": win_name, "forecaster": "ridge",
            "horizon": prm.horizon, "universe": 30, "k_factors": 3,
            "factor_basis": "pca_drop_f1" if prm.drop_f1 else "pca_full",
            "scale_omega_by_tau": prm.scale_omega_by_tau, "center_on_pi": prm.center_on_pi,
            "drop_f1": prm.drop_f1, "slope_shrink": prm.slope_shrink,
            "tc_hurdle_mult": prm.tc_hurdle_mult, "cost_bp": prm.cost_bp,
            "omega_scale": prm.omega_scale, "long_only": prm.long_only,
            "seed": 0, "cell": label, "is_control": False,
        },
        va_frame, metrics,
    )
    return va_net, {**metrics, "spec_id": rec["spec_id"]}


def main() -> None:
    ok, sha = freeze_is_valid()
    if not ok:
        raise SystemExit(f"Freeze invalid: {sha}")
    freeze = yaml.safe_load(FREEZE_PATH.read_text())
    h = int(freeze["horizon"])
    periods = 252.0 / float(h)
    models = ["ridge", "lstm", "patch_itransformer", "sys1_dist", "df_bl", "ts_jepa", "chronos_bolt_small"]

    out_all = {"freeze_sha256": sha, "horizon": h, "windows": {}}

    for win_name in ("BACKWARD", "RETEST"):
        t_win = time.time()
        w_start, w_end = freeze["windows"][win_name]["start"], freeze["windows"][win_name]["end"]
        t0, t1 = pd.Timestamp(w_start), pd.Timestamp(w_end)
        data_start = "1955-01-03" if win_name == "BACKWARD" else "1998-01-02"
        store = DataStore(RAW, data_start, w_end)
        panel = store.panel(30)
        cal = panel.excess.index
        retrain = quarter_ends(cal, t0 - pd.DateOffset(months=4), t1)
        bases = build_bases(panel, retrain, 3, 504)

        # Fama-French Mkt-RF daily series for beta-timing decomposition
        ff_raw = next(iter(store.french("ff_daily").values())) / 100.0
        mkt_col = next(c for c in ff_raw.columns if c.replace("-", "").replace(" ", "").lower().startswith("mkt"))
        mkt_rf = ff_raw[mkt_col].dropna()

        print(f"\n================ WP12 EXPLORATORY ANALYSIS: {win_name} ({w_start}..{w_end}) ================", flush=True)

        # ---- WP12.1 & WP12.3: Forecast skill vs historical mean + cross-sectional IC + per-factor R2
        ridge_a = pd.read_pickle(CACHE / f"v3_{win_name.lower()}_ridge_asset_u30_k3_h{h}.pkl")
        ridge_f = pd.read_pickle(CACHE / f"v3_{win_name.lower()}_ridge_factor_u30_k3_h{h}.pkl")
        rebs = ridge_a["forecast"].index
        hm_asset = build_causal_hist_mean_benchmark(panel, bases, rebs, h, "asset")
        hm_factor = build_causal_hist_mean_benchmark(panel, bases, rebs, h, "factor")

        fc_wp12 = {}
        for m in models:
            ao = pd.read_pickle(CACHE / f"v3_{win_name.lower()}_{m}_asset_u30_k3_h{h}.pkl")
            fo = pd.read_pickle(CACHE / f"v3_{win_name.lower()}_{m}_factor_u30_k3_h{h}.pkl")
            a_fc, a_rl = ao["forecast"], ao["realised"]
            f_fc, f_rl = fo["forecast"], fo["realised"]
            lag = max(1, min(4, len(rebs) // 10))

            cs_ic = cross_sectional_ic(a_fc, a_rl)
            cw_a_hm = clark_west_vs_benchmark(a_fc, hm_asset, a_rl, lag=lag)
            cw_f_hm = clark_west_vs_benchmark(f_fc, hm_factor, f_rl, lag=lag)
            r2_a_hm = r2_vs_benchmark(a_fc, hm_asset, a_rl)
            r2_f_hm = r2_vs_benchmark(f_fc, hm_factor, f_rl)
            r2_a_z = 100.0 * out_of_sample_r2(a_fc.loc[a_fc.index.intersection(a_rl.dropna().index)],
                                              a_rl.dropna())
            r2_f_z = 100.0 * out_of_sample_r2(f_fc.loc[f_fc.index.intersection(f_rl.dropna().index)],
                                              f_rl.dropna())

            per_factor = {}
            for fcol in ("F1", "F2", "F3"):
                sf_fc = f_fc[[fcol]]
                sf_rl = f_rl[[fcol]]
                sf_hm = hm_factor[[fcol]]
                cw_z = clark_west_vs_benchmark(sf_fc, sf_fc * 0.0, sf_rl, lag=lag)
                cw_h = clark_west_vs_benchmark(sf_fc, sf_hm, sf_rl, lag=lag)
                per_factor[fcol] = {
                    "r2_zero_pct": r2_vs_benchmark(sf_fc, sf_fc * 0.0, sf_rl),
                    "cw_p_zero": cw_z["p_value"],
                    "r2_hm_pct": r2_vs_benchmark(sf_fc, sf_hm, sf_rl),
                    "cw_p_hm": cw_h["p_value"],
                }

            fc_wp12[m] = {
                "asset_cs_ic": cs_ic,
                "asset_r2_zero_pct": r2_a_z,
                "asset_r2_hm_pct": r2_a_hm,
                "asset_cw_t_hm": cw_a_hm["statistic"],
                "asset_cw_p_hm": cw_a_hm["p_value"],
                "factor_r2_zero_pct": r2_f_z,
                "factor_r2_hm_pct": r2_f_hm,
                "factor_cw_t_hm": cw_f_hm["statistic"],
                "factor_cw_p_hm": cw_f_hm["p_value"],
                "per_factor": per_factor,
            }
            print(f"  [{m:18s}] CS_IC={cs_ic['mean']:+.4f}(t={cs_ic['t_stat']:+.2f}) | "
                  f"R2_HM(A/F)={r2_a_hm:+.2f}%/{r2_f_hm:+.2f}% (p={cw_a_hm['p_value']:.3f}/{cw_f_hm['p_value']:.3f}) | "
                  f"F1/F2/F3 R2_HM={per_factor['F1']['r2_hm_pct']:+.1f}%/{per_factor['F2']['r2_hm_pct']:+.1f}%/{per_factor['F3']['r2_hm_pct']:+.1f}%",
                  flush=True)

        # ---- WP12.1 (VA beta-timing decomposition) & WP12.2 (corrected breadth) for frozen cells
        all_labels = ("A", "B", "C", "D", "A_star", "A_dof")
        cell_params = {lbl: make_cell_params(freeze, lbl) for lbl in all_labels}
        n_eff_corr = effective_correlation_rank(panel, rebs, cell_params["A"])
        print(f"  30-industry average correlation effective rank N_eff = {n_eff_corr:.2f} (BR_asset = {n_eff_corr*periods:.1f}/yr, BR_factor = {3*periods:.1f}/yr)", flush=True)

        beta_decomp = {}
        breadth_corrected = {}
        live_b_ref, va_b_ref = None, None
        for lbl in all_labels:
            base_c = lbl[0] if lbl[0] in CELL_SPEC else lbl
            spec = CELL_SPEC[base_c]
            prm = cell_params[lbl]
            a_in = ridge_a["forecast"] if spec["target"] == "asset" else None
            f_in = ridge_f["forecast"] if spec["target"] == "factor" else None
            lv = run_cell(base_c, panel, bases, a_in, f_in, prm, t0, t1, neutral=False)
            ct = run_cell(base_c, panel, bases, a_in, f_in, prm, t0, t1, neutral=True, omega_override=lv.omega_path)
            if lbl == "B":
                live_b_ref = lv
                va_b_ref = value_added(lv.returns_net, ct.returns_net)
            bd = beta_timing_decomposition(panel, mkt_rf, lv, ct, h)
            beta_decomp[lbl] = bd
            br_indep = (3.0 * periods) if spec["structure"] == "factor" else (n_eff_corr * periods)
            breadth_corrected[lbl] = {
                "independent_views": 3.0 if spec["structure"] == "factor" else n_eff_corr,
                "breadth_yr_corrected": br_indep,
                "eff_dof_shrinkage": float(lv.diagnostics["effective_dof"].mean()),
            }
            print(f"  Beta decomp {lbl:6s}: total_gross={bd['total_gross_bps_yr']:+.1f}bp | "
                  f"beta_timing={bd['beta_timing_bps_yr']:+.1f}bp (IR={bd['beta_timing_ir']:+.3f}, |dBeta|={bd['mean_abs_active_beta']:.3f}) | "
                  f"resid_gross={bd['resid_gross_bps_yr']:+.1f}bp (IR={bd['resid_gross_ir']:+.3f}) | "
                  f"resid_net={bd['resid_net_bps_yr']:+.1f}bp (IR={bd['resid_net_ir']:+.3f})", flush=True)

        # ---- WP12.4: Matched-centring robustness pairs (identical flags for A and B)
        print("  Running WP12.4 matched-centring pairs & circular-shift placebo...", flush=True)
        matched_centring = {}
        matched_specs = {
            "both_centered_k0": BacktestParams(
                horizon=h, omega_window=int(freeze["omega_window"]), omega_minimum=int(freeze["omega_minimum"]),
                scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, slope_shrink=True,
                tc_hurdle_mult=0.0, cost_bp=10.0,
            ),
            "both_centered_k1": BacktestParams(
                horizon=h, omega_window=int(freeze["omega_window"]), omega_minimum=int(freeze["omega_minimum"]),
                scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, slope_shrink=False,
                tc_hurdle_mult=1.0, cost_bp=10.0,
            ),
            "both_uncentered_k1": BacktestParams(
                horizon=h, omega_window=int(freeze["omega_window"]), omega_minimum=int(freeze["omega_minimum"]),
                scale_omega_by_tau=False, center_on_pi=False, drop_f1=False, slope_shrink=False,
                tc_hurdle_mult=1.0, cost_bp=10.0,
            ),
        }
        for sname, prm_m in matched_specs.items():
            lv_a = run_cell("A", panel, bases, ridge_a["forecast"], None, prm_m, t0, t1, neutral=False)
            ct_a = run_cell("A", panel, bases, ridge_a["forecast"], None, prm_m, t0, t1, neutral=True, omega_override=lv_a.omega_path)
            lv_b = run_cell("B", panel, bases, None, ridge_f["forecast"], prm_m, t0, t1, neutral=False)
            ct_b = run_cell("B", panel, bases, None, ridge_f["forecast"], prm_m, t0, t1, neutral=True, omega_override=lv_b.omega_path)
            va_a, info_a = _record_and_summarise(f"wp12_matched_{sname}", win_name, "A", "A", prm_m, lv_a, ct_a, periods)
            va_b, info_b = _record_and_summarise(f"wp12_matched_{sname}", win_name, "B", "B", prm_m, lv_b, ct_b, periods)
            boot = bootstrap_delta_ir(va_a, va_b, n_boot=10000, seed=0, periods=periods)
            entry = {"cell_A": info_a, "cell_B": info_b, "bootstrap_delta_ir": boot}
            if sname == "both_centered_k0":
                obs_mc, dr_mc = run_placebo_enumeration(
                    panel, bases, ridge_a["forecast"], ridge_f["forecast"],
                    {"A": prm_m, "B": prm_m}, t0, t1, step=1, n_jobs=6,
                    contrasts=(("delta_ir_BA", "B", "A"),),
                )
                entry["placebo_delta_ir_BA"] = summarise_placebo(float(obs_mc["delta_ir_BA"]), dr_mc["delta_ir_BA"])
                entry["placebo_ir_va_A"] = summarise_placebo(float(obs_mc["ir_va_A"]), dr_mc["ir_va_A"])
                entry["placebo_ir_va_B"] = summarise_placebo(float(obs_mc["ir_va_B"]), dr_mc["ir_va_B"])
            matched_centring[sname] = entry
            pl_str = (f" | pl_mean={entry['placebo_delta_ir_BA']['mean']:+.3f} (pct={entry['placebo_delta_ir_BA']['percentile']:.1f}%, p={entry['placebo_delta_ir_BA']['empirical_p']:.3f})"
                      if "placebo_delta_ir_BA" in entry else "")
            print(f"  Matched {sname:18s}: IR_A={info_a['ir_va']:+.3f}(turn={info_a['mean_turnover']:.3f}) | "
                  f"IR_B={info_b['ir_va']:+.3f}(turn={info_b['mean_turnover']:.3f}) | "
                  f"dIR={boot['delta_ir']:+.3f} (p={boot['p_value']:.3f}){pl_str}", flush=True)

        # ---- WP12.5: Ex-post turnover-matched control A*_expost (both frozen A flags & centered A flags)
        print("  Running WP12.5 ex-post turnover-matched controls A*_expost...", flush=True)
        target_turn_b = float(live_b_ref.turnover.mean())
        expost_controls = {}
        for tag, base_prm in (
            ("frozen_A_flags", cell_params["A"]),
            ("centered_A_flags", matched_specs["both_centered_k0"]),
        ):
            lo, hi = -2.0, 4.0
            best = None
            for _ in range(26):
                mid = 0.5 * (lo + hi)
                prm_try = BacktestParams(**{**base_prm.__dict__, "omega_scale": 10.0 ** mid})
                lv = run_cell("A", panel, bases, ridge_a["forecast"], None, prm_try, t0, t1, neutral=False)
                ct = run_cell("A", panel, bases, ridge_a["forecast"], None, prm_try, t0, t1, neutral=True, omega_override=lv.omega_path)
                val = float(lv.turnover.mean())
                best = (10.0 ** mid, prm_try, val, lv, ct)
                if abs(val - target_turn_b) / target_turn_b <= 0.015:
                    break
                if val > target_turn_b:
                    lo = mid
                else:
                    hi = mid
            m_ep, prm_ep, ach_t, lv_ep, ct_ep = best
            va_ep, info_ep = _record_and_summarise(f"wp12_expost_{tag}", win_name, f"A_star_expost_{tag}", "A", prm_ep, lv_ep, ct_ep, periods)
            boot_ep = bootstrap_delta_ir(va_ep, va_b_ref, n_boot=10000, seed=0, periods=periods)
            obs_ep, dr_ep = run_placebo_enumeration(
                panel, bases, ridge_a["forecast"], ridge_f["forecast"],
                {"A_ep": prm_ep, "B": cell_params["B"]}, t0, t1, step=1, n_jobs=6,
                contrasts=(("delta_ir_BAep", "B", "A_ep"),),
            )
            pl_ep = summarise_placebo(float(obs_ep["delta_ir_BAep"]), dr_ep["delta_ir_BAep"])
            expost_controls[tag] = {
                "target_turnover_B": target_turn_b,
                "omega_scale": float(m_ep),
                "achieved_turnover": float(ach_t),
                "cell_info": info_ep,
                "bootstrap_delta_ir_BAep": boot_ep,
                "placebo_delta_ir_BAep": pl_ep,
            }
            print(f"  Ex-post A* ({tag:16s}): target_turn={target_turn_b:.4f}, achieved={ach_t:.4f} (om={m_ep:.3f}) | "
                  f"IR_A*ep={info_ep['ir_va']:+.3f} | dIR(B-A*ep)={boot_ep['delta_ir']:+.3f} (p={boot_ep['p_value']:.3f}) | "
                  f"pl_mean={pl_ep['mean']:+.3f} (pct={pl_ep['percentile']:.1f}%, emp_p={pl_ep['empirical_p']:.3f})",
                  flush=True)

        out_all["windows"][win_name] = {
            "forecasts_wp12": fc_wp12,
            "n_eff_corr": n_eff_corr,
            "beta_timing_decomposition": beta_decomp,
            "breadth_corrected": breadth_corrected,
            "matched_centring": matched_centring,
            "expost_turnover_controls": expost_controls,
        }
        print(f"  Completed {win_name} WP12 in {(time.time() - t_win):.1f} s", flush=True)

    # Also compute exact quarterly statistical power on BACKWARD using actual quarterly placebo SD (WP12.6)
    bw_conf = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    pl_sd = float(bw_conf["placebo"]["delta_ir_BA"]["sd"])
    z95 = stats.norm.ppf(0.95)
    out_all["quarterly_power"] = {
        "placebo_sd": pl_sd,
        "power_at_0_44": float(1.0 - stats.norm.cdf(z95 - 0.44 / pl_sd)),
        "power_at_0_30": float(1.0 - stats.norm.cdf(z95 - 0.30 / pl_sd)),
        "power_at_0_22": float(1.0 - stats.norm.cdf(z95 - 0.22 / pl_sd)),
        "min_detectable_effect_80pct": float((z95 + stats.norm.ppf(0.80)) * pl_sd),
    }
    print(f"\nQuarterly BACKWARD power (placebo SD={pl_sd:.3f}): "
          f"eff=+0.44 -> {100*out_all['quarterly_power']['power_at_0_44']:.1f}%, "
          f"eff=+0.22 -> {100*out_all['quarterly_power']['power_at_0_22']:.1f}%, "
          f"80% MDE = +{out_all['quarterly_power']['min_detectable_effect_80pct']:.2f}")

    out_path = V3_DIR / "wp12_analysis.json"
    out_path.write_text(json.dumps(out_all, indent=2))
    print(f"Saved WP12 analysis -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
