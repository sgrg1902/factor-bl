"""WP6: Full robustness suite and Simonsohn-Simmons-Nelson specification curve.

Runs every variant V2 explored under the frozen ``config/v3_freeze.yaml``
pipeline on BOTH ``RETEST`` (2010-2024) and ``BACKWARD`` (1965-1999):
  * Horizons: 5, 21, 63 trading days
  * Universes: 30 industries, 49 industries (K=4), 25 Size-BM (K=3)
  * Factor bases: statistical PCA with K in {2, 3, 4} and economic FF5 + Momentum
    (starting 1965-07-01 on BACKWARD due to FF5's 1963-07-01 start date)
  * Costs: 0, 5, 10, 20, 30 bp; kappa grid {0.0, 0.25, 0.5, 1.0}; slope_shrink on/off.

Logs every cell run to ``results/v3/spec_registry.csv`` + VA parquets and saves
``results/v3/robustness_summary.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_v3_confirm import get_window_forecast, make_cell_params
from src.backtest import (BacktestParams, build_bases, build_economic_bases,
                          generate_forecasts, quarter_ends, rebalance_dates,
                          run_cell)
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_delta_ir, information_ratio,
                            value_added)
from src.forecaster import TrainConfig
from src.registry import record_backtest_run
from src.sample_lock import freeze_is_valid

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
FREEZE_PATH = ROOT / "config" / "v3_freeze.yaml"


def _get_variant_fc(panel, bases, model: str, target: str, h: int,
                    rebalances: pd.DatetimeIndex, tag: str, train_days: int) -> dict:
    p = CACHE / f"v3_rob_{model}_{target}_{tag}.pkl"
    if p.exists():
        return pd.read_pickle(p)
    om_min = max(6, min(26, int(round(130 / h))))
    om_win = max(12, min(52, int(round(260 / h))))
    prm = BacktestParams(horizon=h, omega_window=om_win, omega_minimum=om_min)
    cfg = TrainConfig(seeds=(0, 1, 2), embargo=h, device="cuda")
    out = generate_forecasts(panel, bases, model, target, prm, cfg, rebalances,
                             train_days=train_days, progress=False)
    pd.to_pickle(out, p)
    return out


def _run_pair(label: str, win_name: str, panel, bases, a_fc, f_fc,
              prm_a: BacktestParams, prm_b: BacktestParams,
              t0: pd.Timestamp, t1: pd.Timestamp,
              forecaster: str, universe: int, k_factors: int,
              factor_basis: str) -> dict:
    periods = 252.0 / float(prm_b.horizon)
    vas, info = {}, {}
    for cell, prm, ain, fin in (("A", prm_a, a_fc, None), ("B", prm_b, None, f_fc)):
        lv = run_cell(cell, panel, bases, ain, fin, prm, t0, t1, neutral=False)
        ct = run_cell(cell, panel, bases, ain, fin, prm, t0, t1, neutral=True,
                      omega_override=lv.omega_path)
        va = value_added(lv.returns_net, ct.returns_net)
        gva = value_added(lv.returns_gross, ct.returns_gross)
        vas[cell] = va
        metrics = {
            "ir_va": float(information_ratio(va, periods=periods)),
            "ir_gross": float(information_ratio(gva, periods=periods)),
            "va_bps_yr": float(va.mean() * periods * 1e4),
            "gross_va_bps_yr": float(gva.mean() * periods * 1e4),
            "net_sharpe": float(annualised(lv.returns_net, periods=periods)["sharpe"]),
            "ctrl_sharpe": float(annualised(ct.returns_net, periods=periods)["sharpe"]),
            "mean_turnover": float(lv.turnover.mean()),
            "ctrl_turnover": float(ct.turnover.mean()),
            "trading_weeks": int((lv.turnover > 1e-4).sum()),
            "eff_dof": float(lv.diagnostics["effective_dof"].mean()),
            "n_periods": int(len(va)),
        }
        rec = record_backtest_run(
            {
                "family": f"v3_robustness_{win_name.lower()}", "window": win_name,
                "forecaster": forecaster, "horizon": prm.horizon, "universe": universe,
                "k_factors": k_factors, "factor_basis": factor_basis,
                "scale_omega_by_tau": prm.scale_omega_by_tau, "center_on_pi": prm.center_on_pi,
                "drop_f1": prm.drop_f1, "slope_shrink": prm.slope_shrink,
                "tc_hurdle_mult": prm.tc_hurdle_mult, "cost_bp": prm.cost_bp,
                "omega_scale": prm.omega_scale, "long_only": prm.long_only,
                "seed": 0, "cell": cell, "is_control": False,
            },
            pd.DataFrame({"va_net": va, "va_gross": gva, "turnover": lv.turnover.reindex(va.index)}),
            metrics,
        )
        info[cell] = {**metrics, "spec_id": rec["spec_id"]}

    boot = bootstrap_delta_ir(vas["A"], vas["B"], n_boot=10000, seed=0, periods=periods)
    return {
        "window": win_name, "variant": label, "forecaster": forecaster,
        "horizon": prm_b.horizon, "universe": universe, "k_factors": k_factors,
        "factor_basis": factor_basis, "cost_bp": prm_b.cost_bp,
        "tc_hurdle_mult_B": prm_b.tc_hurdle_mult, "slope_shrink_B": prm_b.slope_shrink,
        "spec_id_A": info["A"]["spec_id"], "spec_id_B": info["B"]["spec_id"],
        "ir_va_A": info["A"]["ir_va"], "ir_va_B": info["B"]["ir_va"],
        "va_bps_A": info["A"]["va_bps_yr"], "va_bps_B": info["B"]["va_bps_yr"],
        "sharpe_A": info["A"]["net_sharpe"], "sharpe_B": info["B"]["net_sharpe"],
        "turn_A": info["A"]["mean_turnover"], "turn_B": info["B"]["mean_turnover"],
        "trades_B": info["B"]["trading_weeks"],
        "delta_ir_BA": boot["delta_ir"], "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"], "p_value": boot["p_value"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default="RETEST,BACKWARD")
    args = parser.parse_args()

    ok, msg = freeze_is_valid()
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")
    freeze = yaml.safe_load(FREEZE_PATH.read_text())
    primary = freeze["primary_forecaster"]
    h_frozen = int(freeze["horizon"])
    train_days = int(freeze["training_window_rule"]["train_days"])
    jepa_ckpt = CACHE / "ts_jepa_pre2000_u30.pt"

    rows = []
    for win_name in [w.strip() for w in args.windows.split(",") if w.strip()]:
        w_start, w_end = freeze["windows"][win_name]["start"], freeze["windows"][win_name]["end"]
        data_start = "1955-01-03" if win_name == "BACKWARD" else "1998-01-02"
        store = DataStore(RAW, data_start, w_end)
        panel30 = store.panel(30)
        cal30 = panel30.excess.index
        t0, t1 = pd.Timestamp(w_start), pd.Timestamp(w_end)
        ret30 = quarter_ends(cal30, t0 - pd.DateOffset(months=4), t1)
        bases30_k3 = build_bases(panel30, ret30, 3, 504)

        print(f"\n=== WP6 Robustness on {win_name} ({w_start}..{w_end}) ===", flush=True)
        prm_a_base = make_cell_params(freeze, "A")
        prm_b_base = make_cell_params(freeze, "B")

        # 1. Horizon sweep {5, 21, 63}
        fc_by_h = {}
        for h in (5, 21, 63):
            rebs = rebalance_dates(cal30, t0, t1, h)
            if h == h_frozen:
                ao = get_window_forecast(panel30, bases30_k3, primary, "asset", h, rebs, win_name, train_days, jepa_ckpt)
                fo = get_window_forecast(panel30, bases30_k3, primary, "factor", h, rebs, win_name, train_days, jepa_ckpt)
            else:
                ao = _get_variant_fc(panel30, bases30_k3, primary, "asset", h, rebs, f"{win_name.lower()}_u30_k3_h{h}", train_days)
                fo = _get_variant_fc(panel30, bases30_k3, primary, "factor", h, rebs, f"{win_name.lower()}_u30_k3_h{h}", train_days)
            fc_by_h[h] = (ao["forecast"], fo["forecast"])
            om_min = max(6, min(26, int(round(130 / h))))
            om_win = max(12, min(52, int(round(260 / h))))
            pa = BacktestParams(**{**prm_a_base.__dict__, "horizon": h, "omega_window": om_win, "omega_minimum": om_min})
            pb = BacktestParams(**{**prm_b_base.__dict__, "horizon": h, "omega_window": om_win, "omega_minimum": om_min})
            r = _run_pair(f"horizon_h{h}", win_name, panel30, bases30_k3, ao["forecast"], fo["forecast"],
                          pa, pb, t0, t1, primary, 30, 3, "pca_drop_f1" if pb.drop_f1 else "pca_full")
            rows.append(r)
            print(f"  {win_name} h={h:2d}: dIR={r['delta_ir_BA']:+.3f} (p={r['p_value']:.3f})", flush=True)

        a_froz, f_froz = fc_by_h[h_frozen]

        # 2. Cost sweep {0, 5, 10, 20, 30} bp
        for cb in (0.0, 5.0, 10.0, 20.0, 30.0):
            pa = BacktestParams(**{**prm_a_base.__dict__, "cost_bp": cb})
            pb = BacktestParams(**{**prm_b_base.__dict__, "cost_bp": cb})
            r = _run_pair(f"cost_{int(cb)}bp", win_name, panel30, bases30_k3, a_froz, f_froz,
                          pa, pb, t0, t1, primary, 30, 3, "pca_drop_f1" if pb.drop_f1 else "pca_full")
            rows.append(r)

        # 3. Kappa grid {0.0, 0.25, 0.5, 1.0} & slope_shrink on/off
        for kap in (0.0, 0.25, 0.5, 1.0):
            pa = BacktestParams(**{**prm_a_base.__dict__, "tc_hurdle_mult": kap})
            pb = BacktestParams(**{**prm_b_base.__dict__, "tc_hurdle_mult": kap})
            rows.append(_run_pair(f"kappa_{kap}", win_name, panel30, bases30_k3, a_froz, f_froz,
                                  pa, pb, t0, t1, primary, 30, 3, "pca_drop_f1" if pb.drop_f1 else "pca_full"))
        for slp in (False, True):
            pa = BacktestParams(**{**prm_a_base.__dict__, "slope_shrink": slp})
            pb = BacktestParams(**{**prm_b_base.__dict__, "slope_shrink": slp})
            rows.append(_run_pair(f"slope_shrink_{slp}", win_name, panel30, bases30_k3, a_froz, f_froz,
                                  pa, pb, t0, t1, primary, 30, 3, "pca_drop_f1" if pb.drop_f1 else "pca_full"))

        # 4. K in {2, 4} on 30 industries
        rebs_froz = rebalance_dates(cal30, t0, t1, h_frozen)
        for k_alt in (2, 4):
            b_k = build_bases(panel30, ret30, k_alt, 504)
            fk = _get_variant_fc(panel30, b_k, primary, "factor", h_frozen, rebs_froz,
                                 f"{win_name.lower()}_u30_k{k_alt}_h{h_frozen}", train_days)
            rows.append(_run_pair(f"pca_K{k_alt}", win_name, panel30, b_k, a_froz, fk["forecast"],
                                  prm_a_base, prm_b_base, t0, t1, primary, 30, k_alt,
                                  "pca_drop_f1" if prm_b_base.drop_f1 else "pca_full"))

        # 5. Economic factors (FF5 + Momentum; starts 1965-07-01 on BACKWARD due to FF5 1963-07-01 start)
        econ_df = store.economic_factors(include_mkt=False)
        e_start = max(t0, pd.Timestamp("1965-07-01"))
        ret_e = quarter_ends(cal30, e_start - pd.DateOffset(months=4), t1)
        ret_e = ret_e[ret_e >= pd.Timestamp("1965-06-30")]
        econ_bases = build_economic_bases(panel30, econ_df, ret_e, window=504)
        rebs_e = rebs_froz[rebs_froz >= e_start]
        fe = _get_variant_fc(panel30, econ_bases, primary, "factor", h_frozen, rebs_e,
                             f"{win_name.lower()}_u30_econ5_aligned_h{h_frozen}", train_days)
        pb_e = BacktestParams(**{**prm_b_base.__dict__, "drop_f1": False})
        rows.append(_run_pair("econ_ff5_mom", win_name, panel30, econ_bases, a_froz, fe["forecast"],
                              prm_a_base, pb_e, e_start, t1, primary, 30, 5, "econ_ff5_mom"))

        # 6. Alternative universes: 49 industries (K=4; complete cap weights from 1969-07-01) & 25 Size-BM (K=3)
        for u_lbl, u_panel, u_k in (("u49_K4", store.panel(49), 4), ("sbm25_K3", store.panel_size_bm25(), 3)):
            uc = u_panel.excess.index
            u_t0 = max(t0, u_panel.weights.dropna().index[0])
            uret = quarter_ends(uc, u_t0 - pd.DateOffset(months=4), t1)
            ub = build_bases(u_panel, uret, u_k, 504)
            ureb = rebalance_dates(uc, t0, t1, h_frozen)
            ua = _get_variant_fc(u_panel, ub, primary, "asset", h_frozen, ureb, f"{win_name.lower()}_{u_lbl}_h{h_frozen}", train_days)
            uf = _get_variant_fc(u_panel, ub, primary, "factor", h_frozen, ureb, f"{win_name.lower()}_{u_lbl}_h{h_frozen}", train_days)
            r_u = _run_pair(u_lbl, win_name, u_panel, ub, ua["forecast"], uf["forecast"],
                            prm_a_base, prm_b_base, u_t0, t1, primary, u_panel.n_assets, u_k,
                            "pca_drop_f1" if prm_b_base.drop_f1 else "pca_full")
            rows.append(r_u)
            print(f"  {win_name} {u_lbl} ({u_t0.date()}..{t1.date()}): dIR={r_u['delta_ir_BA']:+.3f} (p={r_u['p_value']:.3f})", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(V3_DIR / "robustness_summary.csv", index=False)
    print(f"\nSaved {len(df_out)} robustness rows -> {V3_DIR / 'robustness_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
