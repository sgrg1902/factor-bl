"""WP13: market-timing overlay and cross-sectional positive controls.

Implements WP13_PREREGISTRATION.md (committed f249d14 before any WP13 number was
computed). All results are exploratory and post-freeze; config/v3_freeze.yaml
is not modified.

Usage:
    python run_wp13.py overlay      # Experiment 1 (cached forecasts, seconds)
    python run_wp13.py pc_stage1    # Experiment 2, Stage 1 (trains PC-1, PC-2 on CPU)
    python run_wp13.py pc_stage2    # Experiment 2, Stage 2 (only for Stage-1 passers)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.backtest import (BacktestParams, build_bases, quarter_ends,
                          rebalance_dates)
from src.data_loader import DataStore
from src.evaluation import (optimal_stationary_block_length,
                            stationary_bootstrap_indices)
from src.placebo import admissible_shifts

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
FREEZE = yaml.safe_load((ROOT / "config" / "v3_freeze.yaml").read_text())
DATA_START = "1955-01-03"
H_Q = 63
GAMMA = 3.0
COST = 10.0 / 1e4


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# ----------------------------------------------------------------------------
# Experiment 1: market-timing overlay
# ----------------------------------------------------------------------------

def market_series(panel) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Daily cap-weighted market total return, excess return, and risk-free rate."""
    w_prev = panel.weights.shift(1).fillna(panel.weights)
    mkt_tot = (w_prev * panel.returns).sum(axis=1)
    mkt_ex = (w_prev * panel.excess).sum(axis=1)
    rf = (panel.returns.iloc[:, 0] - panel.excess.iloc[:, 0])
    return mkt_tot, mkt_ex, rf


def hm_forecast(mkt_ex: pd.Series, dt: pd.Timestamp, h: int) -> float:
    """Causal expanding mean of non-overlapping h-day excess returns up to dt."""
    arr = mkt_ex.loc[:dt].to_numpy(dtype=float)
    n_blocks = len(arr) // h
    if n_blocks < 2:
        return 0.0
    tail = arr[len(arr) - n_blocks * h:].reshape(n_blocks, h)
    return float(np.mean(np.prod(1.0 + tail, axis=1) - 1.0))


def sleeve_returns(signal: pd.Series, s2: pd.Series, mkt_hold_ex: pd.Series,
                   mkt_hold_tot: pd.Series, rf_hold: pd.Series,
                   lo: float, hi: float) -> pd.Series:
    """Quarterly net excess returns of the stock/T-bill timing sleeve."""
    e = np.clip(signal.to_numpy() / (GAMMA * s2.to_numpy()), lo, hi)
    r_ex = mkt_hold_ex.to_numpy()
    r_m = mkt_hold_tot.to_numpy()
    r_f = rf_hold.to_numpy()
    out = np.empty(len(e))
    e_drift_prev = None
    for i in range(len(e)):
        cost = 0.0 if e_drift_prev is None else COST * abs(e[i] - e_drift_prev)
        out[i] = e[i] * r_ex[i] - cost
        grow_eq = e[i] * (1.0 + r_m[i])
        grow_all = grow_eq + (1.0 - e[i]) * (1.0 + r_f[i])
        e_drift_prev = grow_eq / grow_all if grow_all != 0 else e[i]
    return pd.Series(out, index=signal.index)


def cer(r: np.ndarray) -> float:
    return float(4.0 * (np.mean(r) - 0.5 * GAMMA * np.var(r)))


def sharpe(r: np.ndarray) -> float:
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd * 2.0) if sd > 0 else float("nan")


def overlay_window(win: str) -> dict:
    w0, w1 = FREEZE["windows"][win]["start"], FREEZE["windows"][win]["end"]
    t0, t1 = pd.Timestamp(w0), pd.Timestamp(w1)
    store = DataStore(RAW, DATA_START, w1)
    panel = store.panel(30)
    cal = panel.excess.index
    retrain = quarter_ends(cal, t0 - pd.DateOffset(months=4), t1)
    bases = build_bases(panel, retrain, 3, 504)
    keys = sorted(bases)

    fa = pd.read_pickle(CACHE / f"v3_{win.lower()}_ridge_asset_u30_k3_h{H_Q}.pkl")["forecast"]
    ff = pd.read_pickle(CACHE / f"v3_{win.lower()}_ridge_factor_u30_k3_h{H_Q}.pkl")["forecast"]
    dates = fa.index.intersection(ff.index)
    dates = dates[(dates >= t0) & (dates <= t1)]

    mkt_tot, mkt_ex, rf = market_series(panel)
    rows = []
    for dt in dates:
        pos = cal.get_loc(dt)
        if pos + H_Q >= len(cal):
            continue
        basis = bases[[k for k in keys if k <= dt][-1]]
        w = panel.weights.loc[dt].to_numpy(dtype=float)
        f1 = np.array([ff.loc[dt].iloc[0], 0.0, 0.0])
        s1 = float(w @ (basis.pseudo_inverse() @ f1))
        s2sig = float(w @ fa.loc[dt].to_numpy(dtype=float))
        fut = slice(pos + 1, pos + 1 + H_Q)
        r_m = float(np.prod(1.0 + mkt_tot.iloc[fut].to_numpy()) - 1.0)
        r_f = float(np.prod(1.0 + rf.iloc[fut].to_numpy()) - 1.0)
        var_q = float(np.var(mkt_ex.iloc[max(0, pos - 251): pos + 1].to_numpy(), ddof=1) * H_Q)
        rows.append({"date": dt, "S1": s1, "S2": s2sig, "HM": hm_forecast(mkt_ex, dt, H_Q),
                     "s2": var_q, "r_mkt": r_m, "r_f": r_f, "r_ex": r_m - r_f})
    df = pd.DataFrame(rows).set_index("date")

    def r2_vs_hm(sig: str) -> float:
        e_s = ((df["r_ex"] - df[sig]) ** 2).mean()
        e_h = ((df["r_ex"] - df["HM"]) ** 2).mean()
        return float(100.0 * (1.0 - e_s / e_h))

    out = {"window": win, "n_quarters": int(len(df)), "bounds": {}}
    out["market_forecast_r2_vs_hm_pct"] = {s: r2_vs_hm(s) for s in ("S1", "S2")}
    shifts = admissible_shifts(len(df), H_Q)
    for lo, hi in ((0.0, 1.5), (0.0, 1.0)):
        key = f"[{lo:g},{hi:g}]"
        r_hm = sleeve_returns(df["HM"], df["s2"], df["r_ex"], df["r_mkt"], df["r_f"], lo, hi).to_numpy()
        res = {"hm_cer_bps": cer(r_hm) * 1e4, "hm_sharpe": sharpe(r_hm), "signals": {}}
        raw_p = {}
        for sig in ("S1", "S2"):
            r_s = sleeve_returns(df[sig], df["s2"], df["r_ex"], df["r_mkt"], df["r_f"], lo, hi).to_numpy()
            gain = (cer(r_s) - cer(r_hm)) * 1e4
            draws = []
            for s in shifts:
                rolled = pd.Series(np.roll(df[sig].to_numpy(), s), index=df.index)
                r_p = sleeve_returns(rolled, df["s2"], df["r_ex"], df["r_mkt"], df["r_f"], lo, hi).to_numpy()
                draws.append((cer(r_p) - cer(r_hm)) * 1e4)
            draws = np.asarray(draws)
            p_emp = float((np.sum(draws >= gain) + 1) / (len(draws) + 1))
            raw_p[sig] = p_emp
            # stationary bootstrap on paired quarters
            rng = np.random.default_rng(0)
            blk = optimal_stationary_block_length(r_s - r_hm)
            idx = stationary_bootstrap_indices(len(r_s), blk, rng, n_paths=10000)
            bs = np.array([(cer(r_s[i]) - cer(r_hm[i])) * 1e4 for i in idx])
            res["signals"][sig] = {
                "cer_bps": cer(r_s) * 1e4, "sharpe": sharpe(r_s),
                "cer_gain_bps": gain, "placebo_mean_bps": float(draws.mean()),
                "placebo_p95_bps": float(np.percentile(draws, 95)),
                "placebo_percentile": float(100.0 * np.mean(draws < gain)),
                "empirical_p": p_emp, "n_shifts": int(len(draws)),
                "boot_ci_bps": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "mean_equity_weight": float(np.mean(np.clip(df[sig] / (GAMMA * df["s2"]), lo, hi))),
            }
        adj = holm(raw_p)
        for sig in adj:
            res["signals"][sig]["holm_p"] = adj[sig]
        res["pass"] = bool(any(res["signals"][s]["cer_gain_bps"] > 0 and adj[s] < 0.05 for s in adj))
        out["bounds"][key] = res
    return out


def run_overlay() -> None:
    t = time.time()
    results = {"prereg_commit": "f249d14", "gamma": GAMMA, "cost_bp": 10.0}
    for win in ("BACKWARD", "RETEST", "FORWARD"):
        try:
            results[win] = overlay_window(win)
        except ValueError as exc:  # FORWARD may be too short for the placebo
            results[win] = {"error": str(exc)}
        print(win, json.dumps(results[win], indent=1), flush=True)
    bw = results["BACKWARD"]["bounds"]["[0,1.5]"]
    results["decision"] = "PASS" if bw["pass"] else "FAIL"
    results["elapsed_s"] = time.time() - t
    (V3_DIR / "wp13_overlay.json").write_text(json.dumps(results, indent=2))
    print("DECISION (BACKWARD, [0,1.5]):", results["decision"])


# ----------------------------------------------------------------------------
# Experiment 2: cross-sectional positive controls
# ----------------------------------------------------------------------------

def cs_ic(forecast: pd.DataFrame, realised: pd.DataFrame) -> dict:
    """Per-date cross-sectional Pearson IC across industries (as run_v3_wp12.py)."""
    idx = forecast.index.intersection(realised.dropna().index)
    ics = []
    for dt in idx:
        f = forecast.loc[dt].to_numpy(dtype=float)
        y = realised.loc[dt].to_numpy(dtype=float)
        if np.std(f) > 1e-12 and np.std(y) > 1e-12:
            ics.append(float(np.corrcoef(f, y)[0, 1]))
    a = np.asarray(ics)
    n = len(a)
    t_stat = float(a.mean() / (a.std(ddof=1) / np.sqrt(n)))
    return {"mean_ic": float(a.mean()), "t_stat": t_stat, "n_dates": int(n),
            "p_one_sided": float(1.0 - stats.t.cdf(t_stat, df=n - 1))}


def window_setup(win: str):
    w0, w1 = FREEZE["windows"][win]["start"], FREEZE["windows"][win]["end"]
    t0, t1 = pd.Timestamp(w0), pd.Timestamp(w1)
    store = DataStore(RAW, DATA_START, w1)
    panel = store.panel(30)
    return t0, t1, panel


def pc1_lasso_forecasts(win: str = "BACKWARD", h: int = 21) -> dict:
    """PC-1: per-industry LassoLarsIC(AIC) on previous-block returns of all 30
    industries, expanding non-overlapping 21-day blocks from 1955, embargo 21."""
    from sklearn.linear_model import LassoLarsIC
    path = CACHE / f"wp13_pc1_{win.lower()}_h{h}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    t0, t1, panel = window_setup(win)
    cal = panel.excess.index
    ex = panel.excess.to_numpy(dtype=float)
    cols = list(panel.excess.columns)
    dates = rebalance_dates(cal, t0, t1, h)
    dates = dates[dates <= t1]
    fc, real = {}, {}
    for dt in dates:
        p = cal.get_loc(dt)
        if p + h >= len(cal):
            continue
        n_blocks = (p + 1) // h
        # block b covers rows (p - h*(n_blocks-b) + 1 .. p - h*(n_blocks-1-b)); last block ends at p
        start = p + 1 - n_blocks * h
        blocks = ex[start: p + 1].reshape(n_blocks, h, -1)
        m = np.prod(1.0 + blocks, axis=1) - 1.0           # (n_blocks, 30), chronological
        # pairs (m[j] -> m[j+1]); target block j+1 must end at or before p - h (embargo)
        x_tr, y_tr = m[:-2], m[1:-1]
        mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0, ddof=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        xs = (x_tr - mu) / sd
        x_now = ((m[-1] - mu) / sd)[None, :]
        row = np.empty(len(cols))
        for i in range(len(cols)):
            mdl = LassoLarsIC(criterion="aic", fit_intercept=True).fit(xs, y_tr[:, i])
            row[i] = float(mdl.predict(x_now)[0])
        fc[dt] = pd.Series(row, index=cols)
        real[dt] = pd.Series(np.prod(1.0 + ex[p + 1: p + 1 + h], axis=0) - 1.0, index=cols)
    out = {"forecast": pd.DataFrame(fc).T.sort_index(),
           "realised": pd.DataFrame(real).T.sort_index()}
    pd.to_pickle(out, path)
    return out


def ridge_quarterly_forecasts(win: str, demean_targets: bool,
                              retrain_limit: int | None = None) -> dict:
    """Frozen Ridge protocol (generate_forecasts) with optional cross-sectionally
    demeaned daily target returns (PC-2). Inputs are unchanged."""
    from src.features import build_sequences
    from src.forecaster import RidgeForecaster, TrainConfig
    tag = "pc2" if demean_targets else "ridgecheck"
    path = CACHE / f"wp13_{tag}_{win.lower()}_h{H_Q}.pkl"
    if path.exists() and retrain_limit is None:
        return pd.read_pickle(path)
    t0, t1, panel = window_setup(win)
    cal = panel.excess.index
    retrain = sorted(quarter_ends(cal, t0 - pd.DateOffset(months=4), t1))
    rebs = pd.read_pickle(CACHE / f"v3_{win.lower()}_ridge_asset_u30_k3_h{H_Q}.pkl")["forecast"].index
    prm = BacktestParams(horizon=H_Q)
    cfg = TrainConfig(seeds=(0, 1, 2), embargo=H_Q, device="cpu")
    train_days = int(FREEZE["training_window_rule"]["train_days"])
    fc = {}
    for i, td in enumerate(retrain[: retrain_limit] if retrain_limit else retrain):
        upper = retrain[i + 1] if i + 1 < len(retrain) else cal[-1]
        due = rebs[(rebs > td) & (rebs <= upper)]
        if len(due) == 0:
            continue
        block = panel.excess.loc[:td].tail(train_days)
        if len(block) < 3 * 252:
            continue
        target = block.sub(block.mean(axis=1), axis=0) if demean_targets else block
        data = build_sequences(block, target, prm.lookback, prm.horizon)
        if len(data) < 200:
            continue
        model = RidgeForecaster(cfg).fit(data)
        for dt in due:
            window = panel.excess.loc[:dt].tail(prm.lookback)
            if len(window) < prm.lookback:
                continue
            fc[dt] = pd.Series(model.predict(window.to_numpy(dtype=np.float32)[None])[0],
                               index=panel.excess.columns)
    out = {"forecast": pd.DataFrame(fc).T.sort_index()}
    if retrain_limit is None:
        pd.to_pickle(out, path)
    return out


def run_pc_stage1() -> None:
    t = time.time()
    win = "BACKWARD"
    cached = pd.read_pickle(CACHE / f"v3_{win.lower()}_ridge_asset_u30_k3_h{H_Q}.pkl")
    # Validity check: the reimplemented loop with raw targets must reproduce the
    # cached frozen Ridge forecasts on the first retrain dates.
    chk = ridge_quarterly_forecasts(win, demean_targets=False, retrain_limit=6)["forecast"]
    common = chk.index.intersection(cached["forecast"].index)
    max_abs_diff = float(np.abs(chk.loc[common] - cached["forecast"].loc[common]).to_numpy().max())
    print(f"reproduction check: {len(common)} dates, max |diff| = {max_abs_diff:.3e}", flush=True)

    frozen = cs_ic(cached["forecast"], cached["realised"])
    pc2 = ridge_quarterly_forecasts(win, demean_targets=True)
    res_pc2 = cs_ic(pc2["forecast"], cached["realised"])
    print("PC-2 done", res_pc2, flush=True)
    pc1 = pc1_lasso_forecasts(win)
    res_pc1 = cs_ic(pc1["forecast"], pc1["realised"])
    print("PC-1 done", res_pc1, flush=True)

    adj = holm({"PC1": res_pc1["p_one_sided"], "PC2": res_pc2["p_one_sided"]})
    out = {"prereg_commit": "f249d14", "window": win,
           "reproduction_check": {"n_dates": int(len(common)), "max_abs_diff": max_abs_diff},
           "frozen_ridge_reference": frozen,
           "PC1": {**res_pc1, "holm_p": adj["PC1"],
                   "pass": bool(res_pc1["mean_ic"] > 0 and adj["PC1"] < 0.05)},
           "PC2": {**res_pc2, "holm_p": adj["PC2"],
                   "pass": bool(res_pc2["mean_ic"] > 0 and adj["PC2"] < 0.05)},
           "elapsed_s": time.time() - t}
    (V3_DIR / "wp13_pc_stage1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def matched_params(h: int) -> BacktestParams:
    return BacktestParams(
        horizon=h, omega_window=int(FREEZE["omega_window"]),
        omega_minimum=int(FREEZE["omega_minimum"]), lam=float(FREEZE["lam"]),
        tau=float(FREEZE["tau"]), cap=float(FREEZE["cap"]),
        long_only=bool(FREEZE["long_only"]), cost_bp=10.0,
        scale_omega_by_tau=False, center_on_pi=True, drop_f1=False,
        slope_shrink=True, tc_hurdle_mult=0.0, omega_scale=1.0,
    )


def run_pc_stage2() -> None:
    from src.backtest import run_cell
    from src.evaluation import bootstrap_delta_ir, information_ratio, value_added
    from src.placebo import run_placebo_enumeration, summarise_placebo
    from src.registry import record_backtest_run

    s1 = json.loads((V3_DIR / "wp13_pc_stage1.json").read_text())
    passers = [k for k in ("PC1", "PC2") if s1[k]["pass"]]
    out = {"prereg_commit": "f249d14", "stage1_passers": passers, "results": {}}
    if not passers:
        out["note"] = "No forecaster passed Stage 1; Stage 2 not run (pre-registered)."
        (V3_DIR / "wp13_pc_stage2.json").write_text(json.dumps(out, indent=2))
        print(out["note"])
        return
    win = "BACKWARD"
    t0, t1, panel = window_setup(win)
    cal = panel.excess.index
    bases = build_bases(panel, quarter_ends(cal, t0 - pd.DateOffset(months=4), t1), 3, 504)
    for name in passers:
        t = time.time()
        h = 21 if name == "PC1" else H_Q
        fc = (pc1_lasso_forecasts(win) if name == "PC1"
              else ridge_quarterly_forecasts(win, demean_targets=True))["forecast"]
        periods = 252.0 / h
        prm = matched_params(h)
        va = {}
        for cell in ("A", "C"):
            live = run_cell(cell, panel, bases, fc, None, prm, t0, t1)
            ctrl = run_cell(cell, panel, bases, fc, None, prm, t0, t1,
                            neutral=True, omega_override=live.omega_path)
            va[cell] = value_added(live.returns_net, ctrl.returns_net)
            va_frame = pd.DataFrame({"va_net": va[cell],
                                     "turnover": live.turnover.reindex(va[cell].index)})
            record_backtest_run(
                {"family": "wp13", "window": win, "forecaster": name.lower(),
                 "horizon": h, "universe": 30, "k_factors": 3, "factor_basis": "pca_full",
                 "scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": False,
                 "slope_shrink": True, "tc_hurdle_mult": 0.0, "cost_bp": 10.0,
                 "omega_scale": 1.0, "long_only": True, "seed": 0, "cell": cell,
                 "is_control": False},
                va_frame, {"ir_va": float(information_ratio(va[cell], periods=periods))},
            )
        boot = bootstrap_delta_ir(va["A"], va["C"], periods=periods)
        dummy_f = pd.DataFrame(0.0, index=fc.index, columns=["F1", "F2", "F3"])
        obs, draws = run_placebo_enumeration(
            panel, bases, fc, dummy_f, {"A": prm, "C": prm}, t0, t1,
            step=1 if h == H_Q else 3, contrasts=(("delta_ir_CA", "C", "A"),))
        out["results"][name] = {
            "horizon": h,
            "ir_va_A": float(information_ratio(va["A"], periods=periods)),
            "ir_va_C": float(information_ratio(va["C"], periods=periods)),
            "va_bps_A": float(va["A"].mean() * periods * 1e4),
            "va_bps_C": float(va["C"].mean() * periods * 1e4),
            "delta_ir_CA": float(obs["delta_ir_CA"]),
            "bootstrap": boot,
            "placebo_delta": summarise_placebo(float(obs["delta_ir_CA"]), draws["delta_ir_CA"]),
            "placebo_A": summarise_placebo(float(obs["ir_va_A"]), draws["ir_va_A"]),
            "placebo_C": summarise_placebo(float(obs["ir_va_C"]), draws["ir_va_C"]),
            "elapsed_s": time.time() - t,
        }
        draws.to_csv(V3_DIR / f"wp13_pc_stage2_{name.lower()}_placebo.csv", index=False)
        print(name, json.dumps(out["results"][name], indent=1), flush=True)
    (V3_DIR / "wp13_pc_stage2.json").write_text(json.dumps(out, indent=2))


def run_pc_retest() -> None:
    """Addendum A (commit fc7a0e1): PC-1 Stage 1 and Stage 2 on RETEST."""
    from src.backtest import run_cell
    from src.evaluation import bootstrap_delta_ir, information_ratio, value_added
    from src.placebo import run_placebo_enumeration, summarise_placebo
    from src.registry import record_backtest_run

    t = time.time()
    win, h = "RETEST", 21
    pc1 = pc1_lasso_forecasts(win, h)
    s1 = cs_ic(pc1["forecast"], pc1["realised"])
    s1["pass"] = bool(s1["mean_ic"] > 0 and s1["p_one_sided"] < 0.05)
    print("Stage 1", s1, flush=True)

    t0, t1, panel = window_setup(win)
    cal = panel.excess.index
    bases = build_bases(panel, quarter_ends(cal, t0 - pd.DateOffset(months=4), t1), 3, 504)
    fc = pc1["forecast"]
    periods = 252.0 / h
    prm = matched_params(h)
    va = {}
    for cell in ("A", "C"):
        live = run_cell(cell, panel, bases, fc, None, prm, t0, t1)
        ctrl = run_cell(cell, panel, bases, fc, None, prm, t0, t1,
                        neutral=True, omega_override=live.omega_path)
        va[cell] = value_added(live.returns_net, ctrl.returns_net)
        record_backtest_run(
            {"family": "wp13", "window": win, "forecaster": "pc1", "horizon": h,
             "universe": 30, "k_factors": 3, "factor_basis": "pca_full",
             "scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": False,
             "slope_shrink": True, "tc_hurdle_mult": 0.0, "cost_bp": 10.0,
             "omega_scale": 1.0, "long_only": True, "seed": 0, "cell": cell,
             "is_control": False},
            pd.DataFrame({"va_net": va[cell],
                          "turnover": live.turnover.reindex(va[cell].index)}),
            {"ir_va": float(information_ratio(va[cell], periods=periods))},
        )
    boot = bootstrap_delta_ir(va["A"], va["C"], periods=periods)
    dummy_f = pd.DataFrame(0.0, index=fc.index, columns=["F1", "F2", "F3"])
    obs, draws = run_placebo_enumeration(
        panel, bases, fc, dummy_f, {"A": prm, "C": prm}, t0, t1,
        step=3, contrasts=(("delta_ir_CA", "C", "A"),))
    draws.to_csv(V3_DIR / "wp13_pc_retest_placebo.csv", index=False)
    out = {
        "prereg_commit": "fc7a0e1", "window": win, "horizon": h, "stage1": s1,
        "stage2": {
            "ir_va_A": float(information_ratio(va["A"], periods=periods)),
            "ir_va_C": float(information_ratio(va["C"], periods=periods)),
            "va_bps_A": float(va["A"].mean() * periods * 1e4),
            "va_bps_C": float(va["C"].mean() * periods * 1e4),
            "delta_ir_CA": float(obs["delta_ir_CA"]),
            "bootstrap": boot,
            "placebo_delta": summarise_placebo(float(obs["delta_ir_CA"]), draws["delta_ir_CA"]),
            "placebo_A": summarise_placebo(float(obs["ir_va_A"]), draws["ir_va_A"]),
            "placebo_C": summarise_placebo(float(obs["ir_va_C"]), draws["ir_va_C"]),
        },
        "elapsed_s": time.time() - t,
    }
    (V3_DIR / "wp13_pc_retest.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "overlay"
    if mode == "pc_retest":
        run_pc_retest()
        sys.exit(0)
    if mode == "overlay":
        run_overlay()
    elif mode == "pc_stage1":
        run_pc_stage1()
    elif mode == "pc_stage2":
        run_pc_stage2()
    else:
        raise SystemExit(f"mode {mode} not implemented yet")
