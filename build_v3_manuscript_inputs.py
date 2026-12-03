"""Build ``results/v3/numbers_payload.json``, ``report_pub/numbers.tex``, and
auto-generated zero-overflow LaTeX tables (``report_pub/tables_v3.tex``) from
the V3 specification registry and confirmatory JSON outputs (WP2.5, WP6, WP8, WP10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from make_numbers import collect_macros_from_v3, write_numbers_tex
from src.tables import build_table_from_registry

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT / "results" / "v3"
V2_TAB = ROOT / "results" / "v2_snapshot" / "tables"
REP_DIR = ROOT / "report_pub"


def _fmt(val: float, spec: str = "+.3f") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    return format(val, spec)


def _fmt_p(val: float) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    if val < 0.0001:
        return "<0.0001"
    return f"{val:.4f}"


def main() -> None:
    reg = pd.read_csv(V3_DIR / "spec_registry.csv")
    freeze = yaml.safe_load((ROOT / "config" / "v3_freeze.yaml").read_text())
    freeze_sha = (V3_DIR / "FREEZE_SHA256").read_text().strip()
    sel_fc = pd.read_csv(V3_DIR / "selection_forecasts.csv")
    sel_ch = json.loads((V3_DIR / "selection_chosen.json").read_text())
    sel_pl = json.loads((V3_DIR / "selection_placebo_diagnosis.json").read_text())
    wp82_h5 = json.loads((V3_DIR / "wp8_2_h5_selection_placebo.json").read_text())
    bw = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt = json.loads((V3_DIR / "confirm_RETEST.json").read_text())
    fw = json.loads((V3_DIR / "confirm_FORWARD.json").read_text())
    rob = pd.read_csv(V3_DIR / "robustness_summary.csv")
    mult = json.loads((V3_DIR / "multiplicity_summary.json").read_text())

    # V2 snapshot verification (M1a, M1b, M1c)
    v2_t1 = pd.read_csv(V2_TAB / "pub_tab01_models_forecast.csv")
    v2_t2 = pd.read_csv(V2_TAB / "pub_tab02_models_portfolio.csv")
    v2_t4 = pd.read_csv(V2_TAB / "pub_tab04_horizon_ladder.csv")
    v2_t5 = pd.read_csv(V2_TAB / "pub_tab05_robustness.csv")
    v2_t3 = pd.read_csv(V2_TAB / "pub_tab03_economic_factors.csv")
    v2_diag = pd.read_csv(V2_TAB / "diag_transmission_summary.csv")
    v2_m7_tab04 = pd.read_csv(V2_TAB / "tab04_headline.csv")

    p: dict[str, dict[str, str]] = {}

    def add(name: str, val: str, src: str) -> None:
        p[name] = {"value": val, "source": src}

    # --- Freeze & Registry ---
    add("FreezeShaShort", freeze_sha[:12], "FREEZE_SHA256")
    add("FreezeShaFull", freeze_sha, "FREEZE_SHA256")
    add("TrainDays", f"{int(freeze['training_window_rule']['train_days']):,}", "v3_freeze.yaml")
    add("FrozenHorizon", str(int(freeze["horizon"])), "v3_freeze.yaml")
    add("OmegaScaleAStar", f"{freeze['matched_controls']['A_star']['omega_scale']:.4f}", "v3_freeze.yaml")
    add("OmegaScaleADof", f"{freeze['matched_controls']['A_dof']['omega_scale']:.2f}", "v3_freeze.yaml")

    # --- Original pre-registered baseline (design_freeze.yaml, LSTM, 2010-2024) ---
    m7_row = v2_m7_tab04.iloc[0]
    add("OrigLstmDeltaIR", _fmt(float(m7_row["delta_ir"]), "+.3f"), "v2_snapshot/tab04_headline.csv")
    add("OrigLstmPval", f"{float(m7_row['p_value']):.2f}", "v2_snapshot/tab04_headline.csv")
    add("OrigLstmCiLo", _fmt(float(m7_row["ci_low"]), "+.2f"), "v2_snapshot/tab04_headline.csv")
    add("OrigLstmCiHi", _fmt(float(m7_row["ci_high"]), "+.2f"), "v2_snapshot/tab04_headline.csv")

    # --- V2 snapshot facts (M1a-M1e, WP6.2) ---
    v2_a_infl = v2_t1[v2_t1["target"] == "asset"]["se_inflation"]
    v2_f_infl = v2_t1[v2_t1["target"] == "factor"]["se_inflation"]
    add("VtwoAssetSeInflMin", f"{v2_a_infl.min():.1f}", "v2_snapshot/pub_tab01_forecasts.csv")
    add("VtwoAssetSeInflMax", f"{v2_a_infl.max():.1f}", "v2_snapshot/pub_tab01_forecasts.csv")
    add("VtwoFactorSeInflMean", f"{v2_f_infl.mean():.2f}", "v2_snapshot/pub_tab01_forecasts.csv")
    v2_ridge_m7 = v2_t4[v2_t4["spec"] == "ridge|h5_M7"].iloc[0]
    add("VtwoBaseVaA", f"{float(v2_ridge_m7['va_bps_A']):+.0f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoBaseVaB", f"{float(v2_ridge_m7['va_bps_B']):+.0f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoCostFiveBpIrB", f"{float(v2_t5[v2_t5['spec']=='ridge|cost_5bp']['ir_va_B'].iloc[0]):+.3f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoSubA", f"{float(v2_t5[v2_t5['spec']=='ridge|regime_2010_2019']['ir_va_B'].iloc[0]):+.2f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoSubB", f"{float(v2_t5[v2_t5['spec']=='ridge|regime_2020_2024']['ir_va_B'].iloc[0]):+.2f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoQtrSysOneDir", f"{float(v2_t4[v2_t4['spec']=='sys1_dist|h63_S2_h0.25']['delta_ir_BA'].iloc[0]):+.2f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoQtrSysOneP", f"{float(v2_t4[v2_t4['spec']=='sys1_dist|h63_S2_h0.25']['p_value'].iloc[0]):.3f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoEconZeroDir", f"{float(v2_t3[v2_t3['spec']=='ridge|econ5_S2_h0']['delta_ir_BA'].iloc[0]):+.2f}", "v2_snapshot/pub_tab03_economic_factors.csv")
    add("VtwoEconZeroP", f"{float(v2_t3[v2_t3['spec']=='ridge|econ5_S2_h0']['p_value'].iloc[0]):.2f}", "v2_snapshot/pub_tab03_economic_factors.csv")
    add("VtwoMonthKQuarterDir", f"{float(v2_t4[v2_t4['spec']=='ridge|h21_S2_h0.25']['delta_ir_BA'].iloc[0]):+.2f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoMonthKQuarterP", f"{float(v2_t4[v2_t4['spec']=='ridge|h21_S2_h0.25']['p_value'].iloc[0]):.2f}", "v2_snapshot/pub_tab04_horizon_ladder.csv")
    add("VtwoUFourNineDir", f"{float(v2_t5[v2_t5['spec']=='ridge|u49_K4_h21_S2']['delta_ir_BA'].iloc[0]):+.2f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoUFourNineP", f"{float(v2_t5[v2_t5['spec']=='ridge|u49_K4_h21_S2']['p_value'].iloc[0]):.2f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoSbmDir", f"{float(v2_t5[v2_t5['spec']=='ridge|sbm25_K3_h21_S2']['delta_ir_BA'].iloc[0]):+.2f}", "v2_snapshot/pub_tab05_robustness.csv")
    add("VtwoSlopeShrinkDir", f"{float(v2_diag[v2_diag['stage']=='5_plus_slope_shrink']['delta_ir_B_minus_A'].iloc[0]):+.3f}", "v2_snapshot/diag_transmission_summary.csv")
    add("VtwoSlopeShrinkP", f"{float(v2_diag[v2_diag['stage']=='5_plus_slope_shrink']['p_value'].iloc[0]):.2f}", "v2_snapshot/diag_transmission_summary.csv")
    add("VtwoKappaOneDir", f"{float(v2_diag[v2_diag['stage']=='4_plus_tc_hurdle']['delta_ir_B_minus_A'].iloc[0]):+.2f}", "v2_snapshot/diag_transmission_summary.csv")

    # --- SELECTION (2000-2009) ---
    core_agg = sel_fc[sel_fc["role"] == "core"].groupby("model")["cw_t_clustered"].mean()
    add("SelRidgeMeanCwT", f"{core_agg['ridge']:.3f}", "selection_forecasts.csv")
    add("SelPatchMeanCwT", f"{core_agg['patch_itransformer']:.3f}", "selection_forecasts.csv")
    add("SelSysOneMeanCwT", f"{core_agg['sys1_dist']:.3f}", "selection_forecasts.csv")
    add("SelLstmMeanCwT", f"{core_agg['lstm']:.3f}", "selection_forecasts.csv")
    add("SelHorizMeanFive", f"{sel_ch['horizon_scores']['5']['mean_AB']:+.3f}", "selection_chosen.json")
    add("SelHorizMeanTwentyOne", f"{sel_ch['horizon_scores']['21']['mean_AB']:+.3f}", "selection_chosen.json")
    add("SelHorizMeanSixtyThree", f"{sel_ch['horizon_scores']['63']['mean_AB']:+.3f}", "selection_chosen.json")
    add("SelIrA", f"{sel_ch['cells']['A']['ir_va']:+.3f}", sel_ch["cells"]["A"]["picked_spec_id"])
    add("SelIrB", f"{sel_ch['cells']['B']['ir_va']:+.3f}", sel_ch["cells"]["B"]["picked_spec_id"])
    add("SelTurnA", f"{sel_ch['cells']['A']['mean_turnover']:.4f}", sel_ch["cells"]["A"]["picked_spec_id"])
    add("SelTurnB", f"{sel_ch['cells']['B']['mean_turnover']:.4f}", sel_ch["cells"]["B"]["picked_spec_id"])
    add("SelTurnAStar", f"{sel_ch['matched_controls']['A_star']['achieved_turnover']:.4f}", sel_ch["matched_controls"]["A_star"]["spec_id"])
    add("SelDofB", f"{sel_ch['cells']['B']['eff_dof']:.3f}", sel_ch["cells"]["B"]["picked_spec_id"])
    add("SelDofADof", f"{sel_ch['matched_controls']['A_dof']['achieved_dof']:.3f}", sel_ch["matched_controls"]["A_dof"]["spec_id"])
    add("SelPlDeltaIR", f"{sel_pl['summary']['delta_ir_BA']['observed']:+.3f}", "selection_placebo_diagnosis.json")
    add("SelPlMeanDeltaIR", f"{sel_pl['summary']['delta_ir_BA']['mean']:+.3f}", "selection_placebo_diagnosis.json")
    add("SelPlAStarGrossVa", f"{sel_pl['decomposition']['A_star']['placebo_mean_va_gross_bps']:+.1f}", "selection_placebo_diagnosis.json")
    add("SelHFivePlCostA", f"{wp82_h5['cells']['A']['pl_mean_cost_diff_bps']:+.1f}", "wp8_2_h5_selection_placebo.json")
    add("SelHFivePlCostB", f"{wp82_h5['cells']['B']['pl_mean_cost_diff_bps']:+.1f}", "wp8_2_h5_selection_placebo.json")
    add("SelHFivePlHeadStart", f"{wp82_h5['delta_ir_BA_placebo_mean']:+.3f}", "wp8_2_h5_selection_placebo.json")
    add("SelHFivePlTradesA", f"{wp82_h5['cells']['A']['pl_mean_trades']:.1f}", "wp8_2_h5_selection_placebo.json")
    add("SelHFivePlTradesB", f"{wp82_h5['cells']['B']['pl_mean_trades']:.1f}", "wp8_2_h5_selection_placebo.json")

    # --- Helper to export window confirmatory metrics ---
    for prefix, wj, wlabel in (("Bw", bw, "confirm_BACKWARD.json"), ("Rt", rt, "confirm_RETEST.json"), ("Fw", fw, "confirm_FORWARD.json")):
        for tgt, tname in (("asset", "Asset"), ("factor", "Factor")):
            ft = wj["forecast_tests"][tgt]
            add(f"{prefix}{tname}Rtwo", _fmt(ft["oos_r2_pct"], "+.2f"), wlabel)
            add(f"{prefix}{tname}CwT", _fmt(ft["cw_t_clustered"], ".3f"), wlabel)
            add(f"{prefix}{tname}CwP", _fmt_p(ft["cw_p_clustered"]), wlabel)
            add(f"{prefix}{tname}SeInfl", _fmt(ft["se_inflation"], ".2f"), wlabel)
            add(f"{prefix}{tname}Ic", _fmt(ft["ic"], "+.3f"), wlabel)
        for c, cname in (("A", "A"), ("B", "B"), ("C", "C"), ("D", "D"), ("A_star", "AStar"), ("A_dof", "ADof")):
            cd = wj["cells"][c]
            sid = cd["spec_id"]
            add(f"{prefix}Ir{cname}", _fmt(cd["ir_va"], "+.3f"), sid)
            add(f"{prefix}GrossIr{cname}", _fmt(cd["ir_gross"], "+.3f"), sid)
            add(f"{prefix}Va{cname}", _fmt(cd["va_bps_yr"], "+.1f"), sid)
            add(f"{prefix}Shp{cname}", _fmt(cd["net_sharpe"], ".3f"), sid)
            add(f"{prefix}CtrlShp{cname}", _fmt(cd["ctrl_sharpe"], ".3f"), sid)
            add(f"{prefix}Turn{cname}", _fmt(cd["mean_turnover"], ".3f"), sid)
            add(f"{prefix}Dof{cname}", _fmt(cd["eff_dof"], ".3f"), sid)
            add(f"{prefix}Trades{cname}", f"{cd['trading_weeks']}/{cd['n_periods']}", sid)
            fl = wj["fundamental_law"][c]
            add(f"{prefix}PostIc{cname}", _fmt(fl["posterior_ic"], "+.3f"), sid)
            add(f"{prefix}Tc{cname}", _fmt(fl["transfer_coef"], "+.3f"), sid)
            add(f"{prefix}Br{cname}", _fmt(fl["breadth_yr"], ".2f"), sid)
        for ck, cname in (("delta_ir_BA", "DeltaIrBA"), ("delta_ir_BAstar", "DeltaIrBAStar")):
            cb = wj["contrasts_bootstrap"][ck]
            add(f"{prefix}{cname}", _fmt(cb["delta_ir"], "+.3f"), wlabel)
            add(f"{prefix}{cname}CiLo", _fmt(cb["ci_low"], "+.3f"), wlabel)
            add(f"{prefix}{cname}CiHi", _fmt(cb["ci_high"], "+.3f"), wlabel)
            add(f"{prefix}{cname}P", _fmt_p(cb["p_value"]), wlabel)
            if ck in wj["placebo"]:
                pl = wj["placebo"][ck]
                add(f"{prefix}Pl{cname}Mean", _fmt(pl["mean"], "+.3f"), wlabel)
                add(f"{prefix}Pl{cname}Sd", _fmt(pl["sd"], ".3f"), wlabel)
                add(f"{prefix}Pl{cname}Pninetyfive", _fmt(pl["p95"], "+.3f"), wlabel)
                add(f"{prefix}Pl{cname}Pct", f"{pl['percentile']:.1f}", wlabel)
                add(f"{prefix}Pl{cname}EmpP", _fmt_p(pl["empirical_p"]), wlabel)
                add(f"{prefix}PlNshifts", str(int(pl["n_draws"])), wlabel)

    # BACKWARD extras: cost sensitivity, subperiods, crash, concentration
    add("BwCostTwentyFiveDir", f"{bw['cost_sensitivity']['25bp']['delta_ir_BA']:+.3f}", "confirm_BACKWARD.json")
    add("BwCostFiftyDir", f"{bw['cost_sensitivity']['50bp']['delta_ir_BA']:+.3f}", "confirm_BACKWARD.json")
    add("BwCostFiftyIrB", f"{bw['cost_sensitivity']['50bp']['ir_va_B']:+.3f}", "confirm_BACKWARD.json")
    add("BwExCrashDir", f"{bw['crash_analysis']['delta_ir_BA_ex_crash']:+.3f}", "confirm_BACKWARD.json")
    add("RtExCrashDir", f"{rt['crash_analysis']['delta_ir_BA_ex_crash']:+.3f}", "confirm_RETEST.json")
    add("RtTopFiveShareB", f"{100.0 * rt['cells']['B']['concentration']['top_5pct_share']:.1f}", rt["cells"]["B"]["spec_id"])
    add("RtExTwentyTwentyIrB", f"{rt['cells']['B']['concentration']['ir_va_ex_2020']:+.3f}", rt["cells"]["B"]["spec_id"])
    add("BwTopFiveShareB", f"{100.0 * bw['cells']['B']['concentration']['top_5pct_share']:.1f}", bw["cells"]["B"]["spec_id"])
    # 2020 COVID episode VA on RETEST and 1974 / 1987 episodes on BACKWARD
    covid_ep = [ep for ep in rt["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("2020")][0]
    add("RtCovidVaA", f"{covid_ep['va_bps_by_cell']['A']:+.1f}", "confirm_RETEST.json")
    add("RtCovidVaB", f"{covid_ep['va_bps_by_cell']['B']:+.1f}", "confirm_RETEST.json")
    ep74 = [ep for ep in bw["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("1974")][0]
    ep87 = [ep for ep in bw["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("1987")][0]
    add("BwCrashSeventyFourA", f"{ep74['va_bps_by_cell']['A']:+,.1f}", "confirm_BACKWARD.json")
    add("BwCrashSeventyFourB", f"{ep74['va_bps_by_cell']['B']:+.1f}", "confirm_BACKWARD.json")
    add("BwCrashEightySevenA", f"{ep87['va_bps_by_cell']['A']:+.1f}", "confirm_BACKWARD.json")
    add("BwCrashEightySevenB", f"{ep87['va_bps_by_cell']['B']:+.1f}", "confirm_BACKWARD.json")

    # Individual BACKWARD robustness anchor macros
    rob_bw_idx = rob[rob["window"] == "BACKWARD"].set_index("variant")
    add("BwRobSbmDir", f"{rob_bw_idx.loc['sbm25_K3', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["sbm25_K3", "spec_id_B"])
    add("BwRobSbmP", f"{rob_bw_idx.loc['sbm25_K3', 'p_value']:.3f}", rob_bw_idx.loc["sbm25_K3", "spec_id_B"])
    add("BwRobHFiveDir", f"{rob_bw_idx.loc['horizon_h5', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["horizon_h5", "spec_id_B"])
    add("BwRobHTwentyOneDir", f"{rob_bw_idx.loc['horizon_h21', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["horizon_h21", "spec_id_B"])
    add("BwRobEconDir", f"{rob_bw_idx.loc['econ_ff5_mom', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["econ_ff5_mom", "spec_id_B"])
    add("BwRobEconP", f"{rob_bw_idx.loc['econ_ff5_mom', 'p_value']:.3f}", rob_bw_idx.loc["econ_ff5_mom", "spec_id_B"])
    add("BwRobUFourNineDir", f"{rob_bw_idx.loc['u49_K4', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["u49_K4", "spec_id_B"])
    add("BwRobUFourNineP", f"{rob_bw_idx.loc['u49_K4', 'p_value']:.3f}", rob_bw_idx.loc["u49_K4", "spec_id_B"])

    # WP6 robustness shares
    for prefix, wname in (("Bw", "BACKWARD"), ("Rt", "RETEST")):
        sub = rob[rob["window"] == wname]
        add(f"{prefix}RobN", str(len(sub)), "robustness_summary.csv")
        add(f"{prefix}RobNPos", str(int((sub["delta_ir_BA"] > 0).sum())), "robustness_summary.csv")
        add(f"{prefix}RobNSig", str(int((sub["p_value"] < 0.05).sum())), "robustness_summary.csv")
        add(f"{prefix}RobMedianDir", f"{sub['delta_ir_BA'].median():+.3f}", "robustness_summary.csv")
        add(f"{prefix}RobMinDir", f"{sub['delta_ir_BA'].min():+.3f}", "robustness_summary.csv")
        add(f"{prefix}RobMaxDir", f"{sub['delta_ir_BA'].max():+.3f}", "robustness_summary.csv")

    # WP7 multiplicity & VA-DSR
    v2m = mult["v2_exploratory_family"]
    add("VtwoMultNSpecs", str(int(v2m["n_specs_evaluated"])), "multiplicity_summary.json")
    add("VtwoMultRawSig", str(int(v2m["raw_n_sig_5pct"])), "multiplicity_summary.json")
    add("VtwoMultHolmSig", str(int(v2m["holm_n_sig_5pct"])), "multiplicity_summary.json")
    add("VtwoMultStepMSig", str(int(v2m["stepm_n_superior_5pct"])), "multiplicity_summary.json")
    add("VtwoMultSpaP", f"{v2m['spa_pvalues']['consistent']:.3f}", "multiplicity_summary.json")
    dsr_bw = mult["v3_confirmatory_family"]["va_dsr"]
    add("BwDsrCellB", f"{dsr_bw['backward_all_cells__cell_B']['dsr']:.3f}", "multiplicity_summary.json")
    add("BwDsrCellA", f"{dsr_bw['backward_all_cells__cell_A']['dsr']:.3f}", "multiplicity_summary.json")
    add("BwDsrN", str(int(dsr_bw["backward_all_cells__cell_B"]["n_trials"])), "multiplicity_summary.json")
    add("BwDsrFullN", str(int(dsr_bw["full_v3_registry_live__cell_B"]["n_trials"])), "multiplicity_summary.json")

    # Save payload and run make_numbers.py
    (V3_DIR / "numbers_payload.json").write_text(json.dumps(p, indent=2))
    macros = collect_macros_from_v3(V3_DIR)
    write_numbers_tex(macros, REP_DIR / "numbers.tex")
    print(f"Wrote {len(macros)} macros -> {REP_DIR / 'numbers.tex'}")

    # =========================================================================
    # Auto-generate compact, zero-overflow LaTeX tables (tables_v3.tex)
    # Every portfolio cell row is validated through build_single_spec_row!
    # =========================================================================
    def _esc(s: str) -> str:
        return s.replace("_", "\\_")

    # Table 1: Forecast skill (H0-F) across BACKWARD and RETEST (primary + secondary)
    model_names = {
        "ridge": "Ridge (primary)",
        "lstm": "LSTM (3 seeds)",
        "patch_itransformer": "PatchTST/iTrans.",
        "sys1_dist": "System-One 7-Bin",
        "df_bl": "DF-BL",
        "ts_jepa": "TS-JEPA$^{\\dagger}$",
        "chronos_bolt_small": "Chronos-Bolt$^{\\dagger}$",
    }
    t1_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Quarterly ($h=63$) forecast-level accuracy and date-clustered Clark--West tests (H0-F) on the pre-sample \\textsc{BACKWARD} window (1965--1999, 139 quarters) and exploratory \\textsc{RETEST} window (2010--2024, 59 quarters). All models refit quarterly on a fixed 9-year rolling window. $^{\\dagger}$TS-JEPA (pre-2000 pretraining) and Chronos-Bolt (undocumented corpus) carry no weight in \\textsc{BACKWARD} claims.}",
        "\\label{tab:forecasts}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}l rrrr rrrr@{}}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textsc{BACKWARD} (1965--1999)} & \\multicolumn{4}{c}{\\textsc{RETEST} (2010--2024)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Forecaster & $R^2_A$ (\\%) & $p_{\\text{CW},A}$ & $R^2_F$ (\\%) & $p_{\\text{CW},F}$ & $R^2_A$ (\\%) & $p_{\\text{CW},A}$ & $R^2_F$ (\\%) & $p_{\\text{CW},F}$ \\\\",
        "\\midrule",
    ]
    for m in ("ridge", "lstm", "patch_itransformer", "sys1_dist", "df_bl", "ts_jepa", "chronos_bolt_small"):
        if m == "ridge":
            ba, bf = bw["forecast_tests"]["asset"], bw["forecast_tests"]["factor"]
            ra, rf = rt["forecast_tests"]["asset"], rt["forecast_tests"]["factor"]
        else:
            ba, bf = bw["secondary_forecasters"][m]["forecast"]["asset"], bw["secondary_forecasters"][m]["forecast"]["factor"]
            ra, rf = rt["secondary_forecasters"][m]["forecast"]["asset"], rt["secondary_forecasters"][m]["forecast"]["factor"]
        t1_lines.append(
            f"{model_names[m]} & {ba['oos_r2_pct']:+.2f} & {_fmt_p(ba['cw_p_clustered'])} & "
            f"{bf['oos_r2_pct']:+.2f} & {_fmt_p(bf['cw_p_clustered'])} & "
            f"{ra['oos_r2_pct']:+.2f} & {_fmt_p(ra['cw_p_clustered'])} & "
            f"{rf['oos_r2_pct']:+.2f} & {_fmt_p(rf['cw_p_clustered'])} \\\\"
        )
    t1_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    # Table 2: Confirmatory portfolio results (BACKWARD & RETEST), single-spec_id verified
    cell_labels = {
        "A": "Cell A (asset views)",
        "B": "Cell B (factor views)",
        "C": "Cell C (asset $\\to$ factor)",
        "D": "Cell D (factor $\\to$ asset)",
        "A_star": "Control $A^*$ (turnover-matched)",
        "A_dof": "Control $A_{\\text{DoF}}$ (DoF-matched)",
    }
    t2_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Confirmatory portfolio value added (VA, net of 10 bp one-way costs) relative to each cell's neutral control under the frozen quarterly Ridge pipeline. Every row draws all columns from a single specification identifier in the registry. Stationary-bootstrap 95\\% CIs use 10,000 resamples with Politis--White block length.}",
        "\\label{tab:portfolio}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\begin{tabular}{@{}l rrrrr rrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{5}{c}{\\textsc{BACKWARD} (1965--1999, 139 qtrs)} & \\multicolumn{5}{c}{\\textsc{RETEST} (2010--2024, 59 qtrs)} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        "Cell & Sharpe & IR(VA) & VA (bp/y) & Turn. & DoF & Sharpe & IR(VA) & VA (bp/y) & Turn. & DoF \\\\",
        "\\midrule",
    ]
    for c in ("A", "B", "C", "D", "A_star", "A_dof"):
        cols_t2 = ["net_sharpe", "ir_va", "va_bps_yr", "mean_turnover", "eff_dof"]
        rb_row = build_table_from_registry(reg, [{"label": c, "spec_id": bw["cells"][c]["spec_id"]}], cols_t2).iloc[0]
        rr_row = build_table_from_registry(reg, [{"label": c, "spec_id": rt["cells"][c]["spec_id"]}], cols_t2).iloc[0]
        t2_lines.append(
            f"{cell_labels[c]} & {rb_row['net_sharpe']:.3f} & {rb_row['ir_va']:+.3f} & {rb_row['va_bps_yr']:+.1f} & "
            f"{rb_row['mean_turnover']:.3f} & {rb_row['eff_dof']:.3f} & "
            f"{rr_row['net_sharpe']:.3f} & {rr_row['ir_va']:+.3f} & {rr_row['va_bps_yr']:+.1f} & "
            f"{rr_row['mean_turnover']:.3f} & {rr_row['eff_dof']:.3f} \\\\"
        )
    t2_lines += [
        "\\midrule",
        f"$\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-\\mathrm{{A}})$ (obs / placebo mean) & \\multicolumn{{5}}{{c}}{{{bw['contrasts_bootstrap']['delta_ir_BA']['delta_ir']:+.3f} [{bw['contrasts_bootstrap']['delta_ir_BA']['ci_low']:+.2f}, {bw['contrasts_bootstrap']['delta_ir_BA']['ci_high']:+.2f}] / {bw['placebo']['delta_ir_BA']['mean']:+.3f} (pct {bw['placebo']['delta_ir_BA']['percentile']:.1f}\\%)}} & "
        f"\\multicolumn{{5}}{{c}}{{{rt['contrasts_bootstrap']['delta_ir_BA']['delta_ir']:+.3f} [{rt['contrasts_bootstrap']['delta_ir_BA']['ci_low']:+.2f}, {rt['contrasts_bootstrap']['delta_ir_BA']['ci_high']:+.2f}] / {rt['placebo']['delta_ir_BA']['mean']:+.3f} (pct {rt['placebo']['delta_ir_BA']['percentile']:.1f}\\%)}} \\\\",
        f"$\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-A^*)$ (obs / placebo mean) & \\multicolumn{{5}}{{c}}{{{bw['contrasts_bootstrap']['delta_ir_BAstar']['delta_ir']:+.3f} [{bw['contrasts_bootstrap']['delta_ir_BAstar']['ci_low']:+.2f}, {bw['contrasts_bootstrap']['delta_ir_BAstar']['ci_high']:+.2f}] / {bw['placebo']['delta_ir_BAstar']['mean']:+.3f} (pct {bw['placebo']['delta_ir_BAstar']['percentile']:.1f}\\%)}} & "
        f"\\multicolumn{{5}}{{c}}{{{rt['contrasts_bootstrap']['delta_ir_BAstar']['delta_ir']:+.3f} [{rt['contrasts_bootstrap']['delta_ir_BAstar']['ci_low']:+.2f}, {rt['contrasts_bootstrap']['delta_ir_BAstar']['ci_high']:+.2f}] / {rt['placebo']['delta_ir_BAstar']['mean']:+.3f} (pct {rt['placebo']['delta_ir_BAstar']['percentile']:.1f}\\%)}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]

    # Table 3: Fundamental-law transmission decomposition (WP8.1)
    t3_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Fundamental-law transmission decomposition on \\textsc{BACKWARD} (1965--1999) and \\textsc{RETEST} (2010--2024): forecast information coefficient (IC), 30-asset posterior tilt IC, Clarke--de Silva--Thorley transfer coefficient (TC), annualised effective breadth ($\\text{BR} = \\text{DoF}\\times 4$), predicted $\\mathrm{IR} = \\mathrm{TC}\\cdot\\mathrm{IC}_{\\text{post}}\\cdot\\sqrt{\\mathrm{BR}}$, and realised gross and net IR(VA).}",
        "\\label{tab:fundlaw}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}l rrrrrrr@{}}",
        "\\toprule",
        "Window / Cell & Fcst IC & Post. IC & TC & BR (/yr) & Pred. IR & Gross IR & Net IR \\\\",
        "\\midrule",
        "\\multicolumn{8}{@{}l}{\\textit{Panel A: \\textsc{BACKWARD} (1965--1999, confirmatory)}} \\\\",
    ]
    for wkey, wobj, header in (
        ("BACKWARD", bw, None),
        ("RETEST", rt, "\\midrule\n\\multicolumn{8}{@{}l}{\\textit{Panel B: \\textsc{RETEST} (2010--2024, exploratory re-test)}} \\\\"),
    ):
        if header:
            t3_lines.append(header)
        for c in ("A", "B", "C", "D", "A_star", "A_dof"):
            fl = wobj["fundamental_law"][c]
            t3_lines.append(
                f"{cell_labels[c]} & {fl['forecast_ic']:+.3f} & {fl['posterior_ic']:+.3f} & "
                f"{fl['transfer_coef']:+.3f} & {fl['breadth_yr']:.2f} & {fl['predicted_ir']:+.3f} & "
                f"{fl['realised_gross_ir']:+.3f} & {fl['realised_net_ir']:+.3f} \\\\"
            )
    t3_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    # Table 4 (Appendix): Full 38-row WP6 Robustness Table (BACKWARD + RETEST side by side!)
    pretty_var = {
        "horizon_h5": "Weekly ($h=5$)",
        "horizon_h21": "Monthly ($h=21$)",
        "horizon_h63": "Quarterly ($h=63$, frozen)",
        "cost_0bp": "Cost 0 bp",
        "cost_5bp": "Cost 5 bp",
        "cost_10bp": "Cost 10 bp (primary)",
        "cost_20bp": "Cost 20 bp",
        "cost_30bp": "Cost 30 bp",
        "kappa_0.0": "Hurdle $\\kappa = 0$",
        "kappa_0.25": "Hurdle $\\kappa = 0.25c$",
        "kappa_0.5": "Hurdle $\\kappa = 0.50c$",
        "kappa_1.0": "Hurdle $\\kappa = 1.00c$",
        "slope_shrink_False": "Slope shrink OFF",
        "slope_shrink_True": "Slope shrink ON",
        "pca_K2": "PCA $K = 2$",
        "pca_K4": "PCA $K = 4$",
        "econ_ff5_mom": "FF5 + Momentum",
        "u49_K4": "49 Industries ($K=4$)",
        "sbm25_K3": "25 Size--BM ($K=3$)",
    }
    rob_bw = rob[rob["window"] == "BACKWARD"].set_index("variant")
    rob_rt = rob[rob["window"] == "RETEST"].set_index("variant")
    t4_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Full robustness sweep across all 19 specification variants under the frozen pipeline on \\textsc{BACKWARD} (1965--1999; 49 industries from July 1969) and \\textsc{RETEST} (2010--2024). All $p$-values use 10,000 stationary-bootstrap resamples matching the 95\\% percentile CIs.}",
        "\\label{tab:robustness}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{@{}l rrrr rrrr@{}}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textsc{BACKWARD} (1965--1999)} & \\multicolumn{4}{c}{\\textsc{RETEST} (2010--2024)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Variant & $\\mathrm{IR}_A$ & $\\mathrm{IR}_B$ & $\\Delta\\mathrm{IR}$ & $p$ & $\\mathrm{IR}_A$ & $\\mathrm{IR}_B$ & $\\Delta\\mathrm{IR}$ & $p$ \\\\",
        "\\midrule",
    ]
    for v in pretty_var:
        rb = rob_bw.loc[v]
        rr = rob_rt.loc[v]
        t4_lines.append(
            f"{pretty_var[v]} & {rb['ir_va_A']:+.3f} & {rb['ir_va_B']:+.3f} & {rb['delta_ir_BA']:+.3f} & {rb['p_value']:.3f} & "
            f"{rr['ir_va_A']:+.3f} & {rr['ir_va_B']:+.3f} & {rr['delta_ir_BA']:+.3f} & {rr['p_value']:.3f} \\\\"
        )
    t4_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    # Table 5 (Appendix): Crash-window episodes (WP8.3)
    t5_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cumulative value added (bps) across rule-defined market crash and 26-week post-trough rebound episodes (value-weighted market drawdown $\\le -20\\%$ from 52-week high) in \\textsc{BACKWARD} and \\textsc{RETEST}.}",
        "\\label{tab:crashes}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{@{}lll r rrrr@{}}",
        "\\toprule",
        "Window & Episode & Trough & Min DD & Qtrs & VA$_A$ (bp) & VA$_B$ (bp) & VA$_D$ (bp) \\\\",
        "\\midrule",
    ]
    for wlbl, wobj in (("BACKWARD", bw), ("RETEST", rt)):
        for ep in wobj["crash_analysis"]["episodes_in_window"]:
            t5_lines.append(
                f"\\textsc{{{wlbl}}} & {ep['start'][:7]}--{ep['end'][:7]} & {ep['trough']} & "
                f"{100.0*ep['min_drawdown']:.1f}\\% & {ep['n_periods']} & "
                f"{ep['va_bps_by_cell']['A']:+.1f} & {ep['va_bps_by_cell']['B']:+.1f} & {ep['va_bps_by_cell']['D']:+.1f} \\\\"
            )
    t5_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    for fname, lines in (
        ("tab1_forecasts.tex", t1_lines),
        ("tab2_portfolio.tex", t2_lines),
        ("tab3_fundlaw.tex", t3_lines),
        ("tab4_robustness.tex", t4_lines),
        ("tab5_crashes.tex", t5_lines),
    ):
        (REP_DIR / fname).write_text(
            "% Auto-generated by build_v3_manuscript_inputs.py -- DO NOT EDIT BY HAND.\n"
            + "\n".join(lines) + "\n"
        )
    print(f"Wrote 5 auto-generated table files -> {REP_DIR}/tab1..tab5_*.tex")


if __name__ == "__main__":
    main()
