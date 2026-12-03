"""Publication-v2 full experimental pipeline.

Executes all phases of the publication roadmap cleanly, caches quarterly
walk-forward forecasts, writes ``config/publication_freeze.yaml``, and produces
all CSV tables under ``results/tables/pub_*.csv``:

  * Exp 1 (pub_tab01_models_forecast.csv, pub_tab02_models_portfolio.csv):
      Full 2x2 benchmark across Ridge, PatchITransformer, Decision-Focused BL,
      Pre-2000 TS-JEPA, and Local System-One 7-Bin Distributional Net (plus
      existing M7 LSTM/GRU reference) under Stage I (M7 baseline) vs. Stage II
      (repaired Bayesian transmission + amortized L1 hurdle sweep).
  * Exp 2 (pub_tab03_economic_factors.csv):
      Economic factor mimicking basis (FF5 spreads SMB/HML/RMW/CMA + Mom) vs.
      Statistical PCA basis (F2, F3).
  * Exp 3 (pub_tab04_horizon_ladder.csv):
      Rebalancing horizon ladder h in {5 (weekly), 21 (monthly), 63 (quarterly)}.
  * Exp 4 (pub_tab05_robustness.csv):
      Universe generalisation (30 ind, 49 ind, 25 Size-BM), regime splits
      (2010-2019 low-rate bull vs. 2020-2024 high-vol/inflation), transaction
      cost break-even sweep {0, 5, 10, 20, 30} bp, and long-short relaxation.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest import (BacktestParams, build_bases, build_economic_bases,
                          generate_forecasts, quarter_ends, rebalance_dates,
                          run_cell)
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_delta_ir, clark_west,
                            deflated_sharpe, forecast_diagnostics,
                            information_ratio, out_of_sample_r2, value_added)
from src.forecaster import TrainConfig
from src.modern_forecasters import pretrain_ts_jepa
from src.views import CELL_SPEC

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
TABLES = ROOT / "results" / "tables"
FREEZE_PUB = ROOT / "config" / "publication_freeze.yaml"

SAMPLE_START, DESIGN_END = "2000-01-03", "2009-12-31"
EVAL_START, SAMPLE_END = "2010-01-04", "2024-12-31"


def _periods_per_year(horizon: int) -> float:
    return 252.0 / float(horizon)


def get_or_train(panel, bases, model: str, target: str, params: BacktestParams,
                 config: TrainConfig, rebalances: pd.DatetimeIndex,
                 tag: str, f_kwargs: dict | None = None) -> dict:
    path = CACHE / f"pub_{model}_{target}_{tag}.pkl"
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)
    t0 = time.time()
    out = generate_forecasts(
        panel, bases, model, target, params, config, rebalances,
        progress=False, forecaster_kwargs=f_kwargs,
    )
    out["elapsed_s"] = time.time() - t0
    pd.to_pickle(out, path)
    print(f"  trained {path.name} in {out['elapsed_s']:.1f} s", flush=True)
    return out


def eval_2x2(label: str, panel, bases, a_out: dict, f_out: dict,
             params: BacktestParams, start: str = EVAL_START,
             end: str = SAMPLE_END, use_native_omega: bool = False,
             n_boot: int = 2000, n_trials: int = 24) -> tuple[list[dict], dict]:
    t_start, t_end = pd.Timestamp(start), pd.Timestamp(end)
    periods = _periods_per_year(params.horizon)
    nom_a = a_out.get("variance") if use_native_omega else None
    nom_f = f_out.get("variance") if use_native_omega else None

    added, cell_rows = {}, []
    for cell in ("A", "B", "C", "D"):
        spec = CELL_SPEC[cell]
        a = a_out["forecast"] if spec["target"] == "asset" else None
        f = f_out["forecast"] if spec["target"] == "factor" else None
        live = run_cell(
            cell, panel, bases, a, f, params, t_start, t_end,
            neutral=False, native_omega_asset=nom_a, native_omega_factor=nom_f,
        )
        ctrl = run_cell(
            cell, panel, bases, a, f, params, t_start, t_end,
            neutral=True, omega_override=live.omega_path,
        )
        va = value_added(live.returns_net, ctrl.returns_net)
        added[cell] = va
        s_live = annualised(live.returns_net, periods=periods)
        s_ctrl = annualised(ctrl.returns_net, periods=periods)
        ir_va = information_ratio(va, periods=periods)
        dsr = deflated_sharpe(
            s_live["sharpe"], len(live.returns_net), n_trials, periods=periods
        )
        cell_rows.append({
            "spec": label,
            "cell": cell,
            "horizon": params.horizon,
            "cost_bp": params.cost_bp,
            "net_sharpe": s_live["sharpe"],
            "ctrl_sharpe": s_ctrl["sharpe"],
            "net_cagr_pct": 100.0 * s_live["cagr"],
            "max_dd_pct": 100.0 * s_live["max_drawdown"],
            "ir_va": ir_va,
            "va_bps_yr": float(va.mean() * periods * 1e4),
            "turnover": float(live.turnover.mean()),
            "cost_bps_yr": float(live.costs.mean() * periods * 1e4),
            "eff_dof": float(live.diagnostics["effective_dof"].mean()),
            "active_share": float(live.diagnostics["active_share"].mean()),
            "dsr": dsr,
        })

    # Re-scale bootstrap IR to the horizon's periods/yr
    boot_ba = bootstrap_delta_ir(added["A"], added["B"], n_boot=n_boot, seed=0)
    scale_fix = np.sqrt(periods / (252.0 / 5.0))
    head = {
        "spec": label,
        "horizon": params.horizon,
        "cost_bp": params.cost_bp,
        "sharpe_A": cell_rows[0]["net_sharpe"],
        "sharpe_B": cell_rows[1]["net_sharpe"],
        "sharpe_C": cell_rows[2]["net_sharpe"],
        "sharpe_D": cell_rows[3]["net_sharpe"],
        "ctrl_sharpe": cell_rows[1]["ctrl_sharpe"],
        "ir_va_A": cell_rows[0]["ir_va"],
        "ir_va_B": cell_rows[1]["ir_va"],
        "ir_va_C": cell_rows[2]["ir_va"],
        "ir_va_D": cell_rows[3]["ir_va"],
        "va_bps_A": cell_rows[0]["va_bps_yr"],
        "va_bps_B": cell_rows[1]["va_bps_yr"],
        "delta_ir_BA": boot_ba["delta_ir"] * scale_fix,
        "ci_low": boot_ba["ci_low"] * scale_fix,
        "ci_high": boot_ba["ci_high"] * scale_fix,
        "p_value": boot_ba["p_value"],
        "turn_A": cell_rows[0]["turnover"],
        "turn_B": cell_rows[1]["turnover"],
        "dof_A": cell_rows[0]["eff_dof"],
        "dof_B": cell_rows[1]["eff_dof"],
        "dsr_B": cell_rows[1]["dsr"],
    }
    return cell_rows, head


def write_publication_freeze(store: DataStore, jepa_meta: dict) -> None:
    payload = {
        "version": "publication-v2",
        "design_sample": [SAMPLE_START, DESIGN_END],
        "evaluation_sample": [EVAL_START, SAMPLE_END],
        "ts_jepa_pretrain_cutoff": jepa_meta["cutoff_date"],
        "ts_jepa_pretrain_days": jepa_meta["n_pretrain_days"],
        "stage2_transmission": {
            "scale_omega_by_tau": False,
            "center_on_pi": True,
            "drop_f1": True,
            "tc_hurdle_grid": [0.0, 0.25, 0.5, 1.0],
        },
        "models": ["ridge", "patch_itransformer", "df_bl", "ts_jepa", "sys1_dist"],
        "horizons": [5, 21, 63],
        "universes": ["30_ind", "49_ind", "25_size_bm"],
        "factor_bases": ["pca_mp", "pca_drop_f1", "ff5_mom_econ"],
        "raw_inputs_sha256": store.manifest(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    payload["config_sha256"] = digest
    FREEZE_PUB.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"Wrote {FREEZE_PUB} ({digest[:12]})", flush=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
    panel30 = store.panel(30)
    cal30 = panel30.excess.index
    retrain30 = quarter_ends(cal30, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
    bases30_k3 = build_bases(panel30, retrain30, 3, 504)
    reb30_w = rebalance_dates(cal30, pd.Timestamp("2009-01-05"), pd.Timestamp(SAMPLE_END), 5)

    # ------------------------------------------------- 0. Pre-2000 TS-JEPA
    print("\n=== [0] Pretraining TS-JEPA strictly on 1926-1999 returns ===", flush=True)
    pre2000 = store.pre2000_returns(30, cutoff="1999-12-31")
    jepa_ckpt = CACHE / "ts_jepa_pre2000_u30.pt"
    t0 = time.time()
    jepa_meta = pretrain_ts_jepa(pre2000, jepa_ckpt, lookback=60, horizon=5, d_embed=32, epochs=25)
    print(f"  TS-JEPA pretrain ready: {jepa_meta['n_pretrain_days']} days ending "
          f"{jepa_meta['cutoff_date']} ({time.time() - t0:.1f} s)", flush=True)
    write_publication_freeze(store, jepa_meta)

    # -------------------------------------- 1. Exp 1: Modern AI Forecasters
    print("\n=== [1] Exp 1: Weekly 2x2 Benchmark Across Modern AI Forecasters ===", flush=True)
    base_params = BacktestParams()
    cfg_3seed = TrainConfig(seeds=(0, 1, 2))

    # Reuse already-cached Ridge if present from diagnostic_sweep
    model_specs = [
        ("ridge", {}),
        ("patch_itransformer", {}),
        ("df_bl", {}),
        ("ts_jepa", {"checkpoint_path": jepa_ckpt}),
        ("sys1_dist", {}),
    ]

    fc_rows, port_heads, port_cells = [], [], []
    cached_models: dict[str, tuple[dict, dict]] = {}

    for m_name, f_kw in model_specs:
        # Check if diagnostic_sweep already cached ridge under old name
        if m_name == "ridge" and (CACHE / "fc_ridge_asset_u30_k3.pkl").exists():
            a_out = pd.read_pickle(CACHE / "fc_ridge_asset_u30_k3.pkl")
            f_out = pd.read_pickle(CACHE / "fc_ridge_factor_u30_k3.pkl")
            print("  reused cached ridge forecasts", flush=True)
        else:
            a_out = get_or_train(panel30, bases30_k3, m_name, "asset", base_params,
                                 cfg_3seed, reb30_w, "u30_k3_h5", f_kw)
            f_out = get_or_train(panel30, bases30_k3, m_name, "factor", base_params,
                                 cfg_3seed, reb30_w, "u30_k3_h5", f_kw)
        cached_models[m_name] = (a_out, f_out)

        for tgt_lbl, out in (("asset", a_out), ("factor", f_out)):
            idx = out["forecast"].index.intersection(out["realised"].index)
            idx = idx[idx >= pd.Timestamp(EVAL_START)]
            fc, rl = out["forecast"].loc[idx], out["realised"].loc[idx]
            cw = clark_west(fc, rl)
            dg = forecast_diagnostics(fc, rl)
            fc_rows.append({
                "model": m_name,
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
            })

        # Evaluate Stage I (M7 baseline) vs Stage II (repaired transmission + hurdle sweep)
        p_m7 = BacktestParams()
        p_s2_no_tc = BacktestParams(scale_omega_by_tau=False, center_on_pi=True,
                                    drop_f1=True, tc_hurdle_mult=0.0)
        p_s2_h25 = BacktestParams(scale_omega_by_tau=False, center_on_pi=True,
                                  drop_f1=True, tc_hurdle_mult=0.25)
        p_s2_h50 = BacktestParams(scale_omega_by_tau=False, center_on_pi=True,
                                  drop_f1=True, tc_hurdle_mult=0.50)

        for tag_p, prm, nat in (
            (f"{m_name}|M7_baseline", p_m7, False),
            (f"{m_name}|S2_repaired_h0", p_s2_no_tc, m_name == "sys1_dist"),
            (f"{m_name}|S2_repaired_h0.25", p_s2_h25, m_name == "sys1_dist"),
            (f"{m_name}|S2_repaired_h0.50", p_s2_h50, m_name == "sys1_dist"),
        ):
            c_rows, head = eval_2x2(tag_p, panel30, bases30_k3, a_out, f_out,
                                    prm, use_native_omega=nat)
            port_cells.extend(c_rows)
            port_heads.append(head)
            print(f"  {tag_p:34s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
                  f"(ctrl={head['ctrl_sharpe']:.3f}) | IR(VA) A={head['ir_va_A']:+.3f} "
                  f"B={head['ir_va_B']:+.3f} | dIR={head['delta_ir_BA']:+.3f} "
                  f"(p={head['p_value']:.3f}) | turn B={head['turn_B']:.3f}", flush=True)

    pd.DataFrame(fc_rows).to_csv(TABLES / "pub_tab01_models_forecast.csv", index=False)
    pd.DataFrame(port_heads).to_csv(TABLES / "pub_tab02_models_portfolio.csv", index=False)
    pd.DataFrame(port_cells).to_csv(TABLES / "pub_tab02b_models_cells.csv", index=False)

    # ------------------------- 2. Exp 2: Economic Factors (FF5+Mom) vs PCA
    print("\n=== [2] Exp 2: Economic Factors (FF5 + Momentum) vs. Statistical PCA ===", flush=True)
    econ_df = store.economic_factors(include_mkt=False)
    econ_bases = build_economic_bases(panel30, econ_df, retrain30, window=504)
    econ_rows = []
    for m_name in ("ridge", "sys1_dist", "df_bl"):
        a_out = cached_models[m_name][0]
        f_econ = get_or_train(panel30, econ_bases, m_name, "factor", base_params,
                              cfg_3seed, reb30_w, "u30_econ5_h5")
        for tag_e, prm in (
            (f"{m_name}|econ5_S2_h0", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, tc_hurdle_mult=0.0)),
            (f"{m_name}|econ5_S2_h0.25", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, tc_hurdle_mult=0.25)),
            (f"{m_name}|econ5_S2_h0.50", BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, tc_hurdle_mult=0.50)),
        ):
            _, head = eval_2x2(tag_e, panel30, econ_bases, a_out, f_econ, prm,
                               use_native_omega=(m_name == "sys1_dist"))
            econ_rows.append(head)
            print(f"  {tag_e:26s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
                  f"| IR(VA) A={head['ir_va_A']:+.3f} B={head['ir_va_B']:+.3f} "
                  f"| dIR={head['delta_ir_BA']:+.3f} (p={head['p_value']:.3f}) | turn B={head['turn_B']:.3f}", flush=True)
    pd.DataFrame(econ_rows).to_csv(TABLES / "pub_tab03_economic_factors.csv", index=False)

    # ------------------------- 3. Exp 3: Horizon Ladder (h = 5, 21, 63)
    print("\n=== [3] Exp 3: Horizon Ladder (Weekly h=5, Monthly h=21, Quarterly h=63) ===", flush=True)
    hor_rows = []
    for h in (5, 21, 63):
        reb_h = rebalance_dates(cal30, pd.Timestamp("2009-01-05"), pd.Timestamp(SAMPLE_END), h)
        om_min = max(6, min(26, int(round(130 / h))))
        om_win = max(12, min(52, int(round(260 / h))))
        p_h_m7 = BacktestParams(horizon=h, omega_window=om_win, omega_minimum=om_min)
        p_h_s2 = BacktestParams(horizon=h, omega_window=om_win, omega_minimum=om_min,
                                scale_omega_by_tau=False, center_on_pi=True,
                                drop_f1=True, tc_hurdle_mult=0.25)
        p_h_s2_0 = BacktestParams(horizon=h, omega_window=om_win, omega_minimum=om_min,
                                  scale_omega_by_tau=False, center_on_pi=True,
                                  drop_f1=True, tc_hurdle_mult=0.0)
        cfg_h = TrainConfig(seeds=(0, 1, 2), embargo=h)

        for m_name in ("ridge", "sys1_dist"):
            if h == 5:
                a_h, f_h = cached_models[m_name]
            else:
                a_h = get_or_train(panel30, bases30_k3, m_name, "asset", p_h_m7, cfg_h, reb_h, f"u30_k3_h{h}")
                f_h = get_or_train(panel30, bases30_k3, m_name, "factor", p_h_m7, cfg_h, reb_h, f"u30_k3_h{h}")
            for tag_h, prm, nat in (
                (f"{m_name}|h{h}_M7", p_h_m7, False),
                (f"{m_name}|h{h}_S2_h0", p_h_s2_0, m_name == "sys1_dist"),
                (f"{m_name}|h{h}_S2_h0.25", p_h_s2, m_name == "sys1_dist"),
            ):
                _, head = eval_2x2(tag_h, panel30, bases30_k3, a_h, f_h, prm, use_native_omega=nat)
                hor_rows.append(head)
                print(f"  {tag_h:24s} | Shp A={head['sharpe_A']:.3f} B={head['sharpe_B']:.3f} "
                      f"(ctrl={head['ctrl_sharpe']:.3f}) | IR(VA) A={head['ir_va_A']:+.3f} "
                      f"B={head['ir_va_B']:+.3f} | dIR={head['delta_ir_BA']:+.3f} "
                      f"(p={head['p_value']:.3f}) | turn B={head['turn_B']:.3f}", flush=True)
    pd.DataFrame(hor_rows).to_csv(TABLES / "pub_tab04_horizon_ladder.csv", index=False)

    # ---------------- 4. Exp 4: Universes, Regimes, Cost & Long-Short Sweeps
    print("\n=== [4] Exp 4: Universes, Regimes, Cost Break-Even & Long-Short Stress Tests ===", flush=True)
    rob_rows = []
    r_a30, r_f30 = cached_models["ridge"]

    # 4a. Regime splits (2010-2019 low-rate bull vs 2020-2024 high-vol/inflation)
    p_reg = BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25)
    for reg_lbl, r_s, r_e in (("regime_2010_2019", "2010-01-04", "2019-12-31"),
                              ("regime_2020_2024", "2020-01-02", "2024-12-31")):
        _, head = eval_2x2(f"ridge|{reg_lbl}", panel30, bases30_k3, r_a30, r_f30, p_reg, start=r_s, end=r_e)
        rob_rows.append(head)

    # 4b. Cost break-even sweep {0, 5, 10, 20, 30} bp + long-short relaxation
    for c_bp in (0.0, 5.0, 10.0, 20.0, 30.0):
        p_c = BacktestParams(cost_bp=c_bp, scale_omega_by_tau=False, center_on_pi=True,
                             drop_f1=True, tc_hurdle_mult=0.25)
        _, head = eval_2x2(f"ridge|cost_{int(c_bp)}bp", panel30, bases30_k3, r_a30, r_f30, p_c)
        rob_rows.append(head)

    p_ls = BacktestParams(long_only=False, cap=0.25, scale_omega_by_tau=False,
                          center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25)
    _, head = eval_2x2("ridge|long_short_S2", panel30, bases30_k3, r_a30, r_f30, p_ls)
    rob_rows.append(head)

    # 4c. Universe generalisation: 49 industries (K=4) & 25 Size-BM portfolios (K=3)
    for u_lbl, u_panel, u_k in (
        ("u49_K4", store.panel(49), 4),
        ("sbm25_K3", store.panel_size_bm25(), 3),
    ):
        u_cal = u_panel.excess.index
        u_ret = quarter_ends(u_cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
        u_bases = build_bases(u_panel, u_ret, u_k, 504)
        u_reb = rebalance_dates(u_cal, pd.Timestamp("2009-01-05"), pd.Timestamp(SAMPLE_END), 21)
        p_u_m7 = BacktestParams(horizon=21, omega_window=12, omega_minimum=6)
        p_u_s2 = BacktestParams(horizon=21, omega_window=12, omega_minimum=6,
                                scale_omega_by_tau=False, center_on_pi=True,
                                drop_f1=True, tc_hurdle_mult=0.25)
        cfg_u = TrainConfig(seeds=(0, 1, 2), embargo=21)
        ua = get_or_train(u_panel, u_bases, "ridge", "asset", p_u_m7, cfg_u, u_reb, f"{u_lbl}_h21")
        uf = get_or_train(u_panel, u_bases, "ridge", "factor", p_u_m7, cfg_u, u_reb, f"{u_lbl}_h21")
        _, head_m7 = eval_2x2(f"ridge|{u_lbl}_h21_M7", u_panel, u_bases, ua, uf, p_u_m7)
        _, head_s2 = eval_2x2(f"ridge|{u_lbl}_h21_S2", u_panel, u_bases, ua, uf, p_u_s2)
        rob_rows.extend([head_m7, head_s2])
        print(f"  {u_lbl:10s} h21 | M7 dIR={head_m7['delta_ir_BA']:+.3f} (Shp B={head_m7['sharpe_B']:.3f}) "
              f"| S2 dIR={head_s2['delta_ir_BA']:+.3f} (Shp B={head_s2['sharpe_B']:.3f}, ctrl={head_s2['ctrl_sharpe']:.3f})",
              flush=True)

    pd.DataFrame(rob_rows).to_csv(TABLES / "pub_tab05_robustness.csv", index=False)
    print("\nAll publication-v2 tables written to results/tables/pub_tab*.csv", flush=True)


if __name__ == "__main__":
    main()
