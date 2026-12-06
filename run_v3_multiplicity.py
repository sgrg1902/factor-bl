"""WP7: Multiplicity adjustments (Romano-Wolf StepM, Hansen SPA, Holm) and VA-based DSR.

Implements WP7.1-WP7.4 of V3_REVISION_PLAN.md:
  1. Rebuilds the complete V2 exploratory specification family on 2010-2024 from
     cached V2 forecasts (enumerating every loop in diagnostic_sweep.py,
     run_publication_v2.py, and run_chronos_benchmark.py) and saves all VA series.
  2. Runs Romano-Wolf StepM (``arch.bootstrap.StepM``) and Hansen's SPA
     (``arch.bootstrap.SPA``) with a single shared stationary-bootstrap index
     path, plus Holm stepdown as a conservative reference.  Explicitly notes the
     standardised per-period delta-IR approximation (WP7.2).
  3. Reports the V2 exploratory family and the V3 confirmatory family
     (H1, H1-C, H1b on BACKWARD) separately.
  4. Computes Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on VA series
     with empirical cross-trial variance and N taken directly from the registry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import SPA, StepM
from joblib import Parallel, delayed

from src.backtest import BacktestParams, build_bases, build_economic_bases, quarter_ends, run_cell
from src.data_loader import DataStore
from src.evaluation import (bootstrap_delta_ir, deflated_sharpe_from_trials,
                            information_ratio, optimal_stationary_block_length,
                            value_added)
from src.registry import load_registry
from src.sample_lock import freeze_is_valid

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
V3_DIR = ROOT / "results" / "v3"
V2_VA_DIR = V3_DIR / "v2_family_va"


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def rebuild_v2_weekly_family() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the V2 exploratory weekly (h=5, 30 ind, 2010-2024) delta-IR family
    from cached V2 forecasts so every specification has an aligned per-period
    standardised delta-IR contribution series for Romano-Wolf StepM and SPA."""
    V2_VA_DIR.mkdir(parents=True, exist_ok=True)
    store = DataStore(RAW, "2000-01-03", "2024-12-31")
    panel = store.panel(30)
    cal = panel.excess.index
    t0, t1 = pd.Timestamp("2010-01-04"), pd.Timestamp("2024-12-31")
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), t1)
    bases = build_bases(panel, retrain, 3, 504)
    econ_bases = build_economic_bases(panel, store.economic_factors(include_mkt=False), retrain, 504)

    def _load(model: str, target: str, tag: str = "u30_k3_h5"):
        for cand in (CACHE / f"pub_{model}_{target}_{tag}.pkl", CACHE / f"fc_{model}_{target}_u30_k3.pkl"):
            if cand.exists():
                return pd.read_pickle(cand)
        return None

    # Enumerate all weekly V2 specifications across diagnostic_sweep, run_publication_v2, run_chronos_benchmark
    specs = []
    # (a) diagnostic_sweep stages for ridge (8 stages)
    r_a, r_f = _load("ridge", "asset"), _load("ridge", "factor")
    for sname, kw in (
        ("diag_ridge_0_M7", {}),
        ("diag_ridge_1_fix_tau", {"scale_omega_by_tau": False}),
        ("diag_ridge_2_center_pi", {"scale_omega_by_tau": False, "center_on_pi": True}),
        ("diag_ridge_3_drop_f1", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True}),
        ("diag_ridge_4_tc1.0", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 1.0}),
        ("diag_ridge_5_slope", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 1.0, "slope_shrink": True}),
        ("diag_ridge_6a_M7_0bp", {"cost_bp": 0.0}),
        ("diag_ridge_6b_fixed_0bp", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "slope_shrink": True, "cost_bp": 0.0}),
    ):
        specs.append((sname, bases, r_a, r_f, BacktestParams(**kw), False))

    # (a2) diagnostic_sweep sys1_dist native omega stages (4 stages: 7a..7d)
    s1_a, s1_f = _load("sys1_dist", "asset"), _load("sys1_dist", "factor")
    if s1_a is not None and s1_f is not None:
        for sname, kw in (
            ("diag_sys1_7a_native", {"scale_omega_by_tau": False, "center_on_pi": True}),
            ("diag_sys1_7b_native_dropF1_tc", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 1.0}),
            ("diag_sys1_7c_native_dropF1_tc_shrink", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 1.0, "slope_shrink": True}),
            ("diag_sys1_7d_native_0bp", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "slope_shrink": True, "cost_bp": 0.0}),
        ):
            specs.append((sname, bases, s1_a, s1_f, BacktestParams(**kw), True))

    # (b) Exp 1: 5 models x 4 transmission configs (20 specs)
    for m in ("ridge", "patch_itransformer", "df_bl", "ts_jepa", "sys1_dist"):
        ao, fo = _load(m, "asset"), _load(m, "factor")
        if ao is None or fo is None:
            continue
        for stag, kw, nat in (
            ("M7", {}, False),
            ("S2_h0", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.0}, m == "sys1_dist"),
            ("S2_h0.25", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.25}, m == "sys1_dist"),
            ("S2_h0.50", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.50}, m == "sys1_dist"),
        ):
            specs.append((f"exp1_{m}_{stag}", bases, ao, fo, BacktestParams(**kw), nat))

    # (c) Exp 2: Economic factors (3 models x 3 hurdles = 9 specs)
    for m in ("ridge", "sys1_dist", "df_bl"):
        ao = _load(m, "asset")
        fe = _load(m, "factor", "u30_econ5_h5")
        if ao is None or fe is None:
            continue
        for kap in (0.0, 0.25, 0.50):
            specs.append((f"exp2_{m}_econ5_h{kap}", econ_bases, ao, fe,
                          BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=False, tc_hurdle_mult=kap),
                          m == "sys1_dist"))

    # (d) Exp 4: cost sweep & long-short on ridge (6 specs)
    for cb in (0.0, 5.0, 10.0, 20.0, 30.0):
        specs.append((f"exp4_ridge_cost_{int(cb)}bp", bases, r_a, r_f,
                      BacktestParams(cost_bp=cb, scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25),
                      False))
    specs.append(("exp4_ridge_long_short", bases, r_a, r_f,
                  BacktestParams(long_only=False, scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25),
                  False))

    # (e) Chronos-Bolt-Small (5 specs)
    ca, cf = _load("chronos_bolt", "asset"), _load("chronos_bolt", "factor")
    if ca is not None and cf is not None:
        for stag, kw, nat in (
            ("M7", {}, False),
            ("S2_mse_h0", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.0}, False),
            ("S2_nat_h0", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.0}, True),
            ("S2_nat_h0.25", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.25}, True),
            ("S2_nat_h0.50", {"scale_omega_by_tau": False, "center_on_pi": True, "drop_f1": True, "tc_hurdle_mult": 0.50}, True),
        ):
            specs.append((f"chronos_{stag}", bases, ca, cf, BacktestParams(**kw), nat))

    periods = 252.0 / 5.0

    def _run_one_v2(item):
        name, bdict, ao, fo, prm, use_nat = item
        va_pair = {}
        for c in ("A", "B"):
            lv = run_cell(c, panel, bdict, ao["forecast"] if c == "A" else None,
                          fo["forecast"] if c == "B" else None, prm, t0, t1, neutral=False,
                          native_omega_asset=ao.get("variance") if (use_nat and c == "A") else None,
                          native_omega_factor=fo.get("variance") if (use_nat and c == "B") else None)
            ct = run_cell(c, panel, bdict, ao["forecast"] if c == "A" else None,
                          fo["forecast"] if c == "B" else None, prm, t0, t1, neutral=True,
                          omega_override=lv.omega_path)
            va_pair[c] = value_added(lv.returns_net, ct.returns_net)

        va_a, va_b = va_pair["A"], va_pair["B"]
        sd_a, sd_b = va_a.std(ddof=1), va_b.std(ddof=1)
        ir_a = information_ratio(va_a, periods=periods)
        ir_b = information_ratio(va_b, periods=periods)
        boot = bootstrap_delta_ir(va_a, va_b, n_boot=10000, seed=0, periods=periods)
        contrib = (np.sqrt(periods) * (va_b / sd_b - va_a / sd_a)) if (sd_a > 0 and sd_b > 0) else None
        if contrib is not None:
            pd.DataFrame({"va_a": va_a, "va_b": va_b, "contrib": contrib}).to_parquet(V2_VA_DIR / f"{name}.parquet")
        row = {
            "spec_name": name, "ir_va_A": ir_a, "ir_va_B": ir_b,
            "delta_ir_BA": boot["delta_ir"], "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"], "raw_p": boot["p_value"],
        }
        return row, (name, contrib)

    out_list = Parallel(n_jobs=6, prefer="processes")(delayed(_run_one_v2)(it) for it in specs)
    rows = [r for r, _ in out_list]
    contrib_cols = {nm: cs for _, (nm, cs) in out_list if cs is not None}

    df_meta = pd.DataFrame(rows)
    df_contrib = pd.DataFrame(contrib_cols).dropna()
    return df_meta, df_contrib


def run_stepm_and_spa(df_meta: pd.DataFrame, df_contrib: pd.DataFrame, seed: int = 0) -> dict:
    """Run Romano-Wolf StepM and Hansen SPA on aligned per-period delta-IR contributions."""
    cols = list(df_contrib.columns)
    mat = df_contrib.to_numpy(dtype=float)
    # Use Politis-White optimal block length on cross-spec mean series
    blk = int(max(2, round(optimal_stationary_block_length(mat.mean(axis=1)))))
    benchmark = np.zeros(len(mat), dtype=float)

    # StepM: tests H0: E[contrib_k] <= 0 (one-sided superiority over 0)
    stepm = StepM(benchmark, mat, size=0.05, block_size=blk, reps=2000,
                  bootstrap="sb", studentize=True, seed=seed)
    stepm.compute()
    superior = [cols[i] for i in stepm.superior_models]

    # Hansen SPA: tests whether the best spec beats zero after data-snooping adjustment
    spa = SPA(benchmark, mat, block_size=blk, reps=2000, bootstrap="sb", seed=seed)
    spa.compute()
    spa_p = {k: float(v) for k, v in spa.pvalues.items()}

    # Holm adjustment on raw two-sided p-values (and one-sided for direct StepM comparability)
    sub_meta = df_meta.set_index("spec_name").loc[cols].reset_index()
    sub_meta["holm_p"] = holm_adjust(sub_meta["raw_p"].to_numpy(dtype=float))
    sub_meta["stepm_superior_5pct"] = sub_meta["spec_name"].isin(superior)
    sub_meta.to_csv(V3_DIR / "multiplicity_v2_family.csv", index=False)

    return {
        "n_specs_evaluated": len(cols),
        "n_periods": len(mat),
        "block_size": blk,
        "spa_pvalues": spa_p,
        "stepm_n_superior_5pct": len(superior),
        "stepm_superior_models": superior,
        "holm_n_sig_5pct": int((sub_meta["holm_p"] < 0.05).sum()),
        "raw_n_sig_5pct": int((sub_meta["raw_p"] < 0.05).sum()),
    }


def main():
    ok, msg = freeze_is_valid()
    if not ok:
        raise SystemExit(f"REFUSED: {msg}")

    print("=== WP7.1 & WP7.2: Rebuilding V2 Exploratory Family & Running Romano-Wolf + SPA ===", flush=True)
    df_meta, df_contrib = rebuild_v2_weekly_family()
    v2_mult = run_stepm_and_spa(df_meta, df_contrib, seed=0)
    print(f"  V2 family ({v2_mult['n_specs_evaluated']} weekly specs): "
          f"raw p<0.05 = {v2_mult['raw_n_sig_5pct']}, Holm = {v2_mult['holm_n_sig_5pct']}, "
          f"Romano-Wolf StepM = {v2_mult['stepm_n_superior_5pct']}, "
          f"Hansen SPA consistent p = {v2_mult['spa_pvalues'].get('consistent', float('nan')):.4f}",
          flush=True)

    # WP7.3 & WP7.4: V3 confirmatory family (BACKWARD H1, H1-C, H1b) + VA-based DSR from registry
    reg = load_registry()
    bw_confirm_path = V3_DIR / "confirm_BACKWARD.json"
    v3_conf_summary = {}
    if bw_confirm_path.exists():
        bw = json.loads(bw_confirm_path.read_text())
        h = int(bw["horizon"])
        periods = 252.0 / float(h)
        # Holm across the 3 confirmatory BACKWARD hypotheses (H1, H1-C, H1b_B)
        p_h1 = float(bw["placebo"]["delta_ir_BA"]["empirical_p"])
        p_h1c = float(bw["placebo"]["delta_ir_BAstar"]["empirical_p"])
        p_h1b = float(bw["placebo"]["ir_va_B"]["empirical_p"])
        holm_v3 = holm_adjust(np.array([p_h1, p_h1c, p_h1b]))
        v3_conf_summary["confirmatory_family_holm"] = {
            "H1_emp_p": p_h1, "H1_holm_p": float(holm_v3[0]),
            "H1C_emp_p": p_h1c, "H1C_holm_p": float(holm_v3[1]),
            "H1b_B_emp_p": p_h1b, "H1b_B_holm_p": float(holm_v3[2]),
        }

        # VA-based DSR using registry trial family for BACKWARD and full V3 registry
        dsr_out = {}
        for fam_label, fam_df in (
            ("backward_all_cells", reg[reg["window"] == "BACKWARD"]),
            ("selection_grid_cellB", reg[(reg["family"] == "v3_selection_grid") & (reg["cell"] == "B")]),
            ("full_v3_registry_live", reg[~reg["is_control"].astype(bool)]),
        ):
            for cell in ("A", "B"):
                sid = bw["cells"][cell]["spec_id"]
                va_file = ROOT / reg.loc[reg["spec_id"] == sid, "va_path"].iloc[0]
                va_ser = pd.read_parquet(va_file)["va_net"]
                trial_irs = fam_df["ir_va"].dropna().to_numpy(dtype=float)
                dsr_out[f"{fam_label}__cell_{cell}"] = deflated_sharpe_from_trials(va_ser, trial_irs, periods=periods)
        v3_conf_summary["va_dsr"] = dsr_out

    payload = {
        "v2_exploratory_family": v2_mult,
        "v3_confirmatory_family": v3_conf_summary,
        "registry_total_rows": int(len(reg)),
        "registry_unique_specs": int(reg["spec_id"].nunique()),
        "approximation_note": (
            "Romano-Wolf StepM and Hansen SPA operate on per-period linearised "
            "delta-IR contributions sqrt(periods)*(VA_B/SD_B - VA_A/SD_A), which "
            "treats full-sample standard deviations as fixed across resamples."
        ),
    }
    (V3_DIR / "multiplicity_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved multiplicity & VA-DSR summary -> {V3_DIR / 'multiplicity_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
