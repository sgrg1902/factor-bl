"""Build ``results/v3/numbers_payload.json``, ``report_pub/numbers.tex``, and
auto-generated zero-overflow LaTeX tables for the WP12 JPM manuscript."""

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
REP_DIR.mkdir(parents=True, exist_ok=True)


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



PLAIN_WINDOW_RULES = [
    ("Scorecard on \\textsc{BACKWARD} (1965--1999)", "Scorecard for the 1965--1999 Window"),
    ("Panel A: BACKWARD (1965--1999, ", "Panel A: 1965--1999 ("),
    ("Panel B: RETEST (2010--2024, ", "Panel B: 2010--2024 ("),
    ("\\textsc{BACKWARD} (1965--1999, ", "1965--1999 ("),
    ("\\textsc{RETEST} (2010--2024, ", "2010--2024 ("),
    ("\\textsc{SELECTION} (2000--2009, ", "2000--2009 ("),
    ("\\textsc{BACKWARD} (1965--1999)", "1965--1999"),
    ("\\textsc{RETEST} (2010--2024)", "2010--2024"),
    ("\\textsc{SELECTION} (2000--2009)", "2000--2009"),
    ("\\textsc{FORWARD} (2025--2026)", "2025--2026"),
    ("\\textsc{BACKWARD}", "1965--1999"),
    ("\\textsc{RETEST}", "2010--2024"),
    ("\\textsc{SELECTION}", "2000--2009"),
    ("\\textsc{FORWARD}", "2025--2026"),
]


def plain_window_names(text: str) -> str:
    """Replace internal capitalised window codes with plain year spans (JPM register)."""
    for old, new in PLAIN_WINDOW_RULES:
        text = text.replace(old, new)
    return text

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
    wp12 = json.loads((V3_DIR / "wp12_analysis.json").read_text())
    bw12 = wp12["windows"]["BACKWARD"]
    rt12 = wp12["windows"]["RETEST"]

    v2_t1 = pd.read_csv(V2_TAB / "pub_tab01_models_forecast.csv")
    v2_t3 = pd.read_csv(V2_TAB / "pub_tab03_economic_factors.csv")
    v2_t4 = pd.read_csv(V2_TAB / "pub_tab04_horizon_ladder.csv")
    v2_t5 = pd.read_csv(V2_TAB / "pub_tab05_robustness.csv")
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

    # --- V2 snapshot facts ---
    v2_a_infl = v2_t1[v2_t1["target"] == "asset"]["se_inflation"]
    v2_f_infl = v2_t1[v2_t1["target"] == "factor"]["se_inflation"]
    add("VtwoAssetSeInflMin", f"{v2_a_infl.min():.1f}", "v2_snapshot/pub_tab01_models_forecast.csv")
    add("VtwoAssetSeInflMax", f"{v2_a_infl.max():.1f}", "v2_snapshot/pub_tab01_models_forecast.csv")
    add("VtwoFactorSeInflMean", f"{v2_f_infl.mean():.2f}", "v2_snapshot/pub_tab01_models_forecast.csv")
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

    # --- Confirmatory window metrics ---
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

    # --- WP12 New Macros (ranking IC, per-factor R2, historical-mean benchmark, beta-timing, breadth, matched centring, ex-post A*, power) ---
    for prefix, w12 in (("Bw", bw12), ("Rt", rt12)):
        rf = w12["forecasts_wp12"]["ridge"]
        add(f"{prefix}RidgeCsIc", f"{rf['asset_cs_ic']['mean']:+.4f}", "wp12_analysis.json")
        add(f"{prefix}RidgeCsIcT", f"{rf['asset_cs_ic']['t_stat']:+.2f}", "wp12_analysis.json")
        add(f"{prefix}RidgeAssetRtwoHm", f"{rf['asset_r2_hm_pct']:+.2f}", "wp12_analysis.json")
        add(f"{prefix}RidgeAssetCwPHm", _fmt_p(rf["asset_cw_p_hm"]), "wp12_analysis.json")
        add(f"{prefix}RidgeFactorRtwoHm", f"{rf['factor_r2_hm_pct']:+.2f}", "wp12_analysis.json")
        add(f"{prefix}RidgeFactorCwPHm", _fmt_p(rf["factor_cw_p_hm"]), "wp12_analysis.json")
        for fcol in ("F1", "F2", "F3"):
            fn = {"F1": "Fone", "F2": "Ftwo", "F3": "Fthree"}[fcol]
            add(f"{prefix}Ridge{fn}RtwoHm", f"{rf['per_factor'][fcol]['r2_hm_pct']:+.1f}", "wp12_analysis.json")
            add(f"{prefix}Ridge{fn}RtwoZero", f"{rf['per_factor'][fcol]['r2_zero_pct']:+.1f}", "wp12_analysis.json")
        add(f"{prefix}NeffCorr", f"{w12['n_eff_corr']:.2f}", "wp12_analysis.json")
        add(f"{prefix}BrAssetIndep", f"{w12['breadth_corrected']['A']['breadth_yr_corrected']:.1f}", "wp12_analysis.json")
        add(f"{prefix}BrFactorIndep", f"{w12['breadth_corrected']['B']['breadth_yr_corrected']:.1f}", "wp12_analysis.json")
        for c, cn in (("A", "A"), ("B", "B"), ("D", "D"), ("A_star", "AStar")):
            bd = w12["beta_timing_decomposition"][c]
            add(f"{prefix}BetaTimingVa{cn}", f"{bd['beta_timing_bps_yr']:+.1f}", "wp12_analysis.json")
            add(f"{prefix}BetaTimingIr{cn}", f"{bd['beta_timing_ir']:+.3f}", "wp12_analysis.json")
            add(f"{prefix}AbsBeta{cn}", f"{bd['mean_abs_active_beta']:.3f}", "wp12_analysis.json")
            add(f"{prefix}ResidGrossVa{cn}", f"{bd['resid_gross_bps_yr']:+.1f}", "wp12_analysis.json")
            add(f"{prefix}ResidNetVa{cn}", f"{bd['resid_net_bps_yr']:+.1f}", "wp12_analysis.json")
            add(f"{prefix}ResidNetIr{cn}", f"{bd['resid_net_ir']:+.3f}", "wp12_analysis.json")
        # Matched centring
        mc0 = w12["matched_centring"]["both_centered_k0"]
        mc1 = w12["matched_centring"]["both_centered_k1"]
        mu1 = w12["matched_centring"]["both_uncentered_k1"]
        add(f"{prefix}MatchCentZeroIrA", f"{mc0['cell_A']['ir_va']:+.3f}", mc0["cell_A"]["spec_id"])
        add(f"{prefix}MatchCentZeroIrB", f"{mc0['cell_B']['ir_va']:+.3f}", mc0["cell_B"]["spec_id"])
        add(f"{prefix}MatchCentZeroDir", f"{mc0['bootstrap_delta_ir']['delta_ir']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}MatchCentZeroP", f"{mc0['bootstrap_delta_ir']['p_value']:.3f}", "wp12_analysis.json")
        add(f"{prefix}MatchCentZeroPlMean", f"{mc0['placebo_delta_ir_BA']['mean']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}MatchCentZeroPlPct", f"{mc0['placebo_delta_ir_BA']['percentile']:.1f}", "wp12_analysis.json")
        add(f"{prefix}MatchCentZeroPlEmpP", f"{mc0['placebo_delta_ir_BA']['empirical_p']:.3f}", "wp12_analysis.json")
        add(f"{prefix}MatchCentOneDir", f"{mc1['bootstrap_delta_ir']['delta_ir']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}MatchUncOneDir", f"{mu1['bootstrap_delta_ir']['delta_ir']:+.3f}", "wp12_analysis.json")
        # Ex-post turnover-matched controls
        epf = w12["expost_turnover_controls"]["frozen_A_flags"]
        epc = w12["expost_turnover_controls"]["centered_A_flags"]
        add(f"{prefix}ExPostFrozTurn", f"{epf['achieved_turnover']:.4f}", epf["cell_info"]["spec_id"])
        add(f"{prefix}ExPostFrozIrA", f"{epf['cell_info']['ir_va']:+.3f}", epf["cell_info"]["spec_id"])
        add(f"{prefix}ExPostFrozDir", f"{epf['bootstrap_delta_ir_BAep']['delta_ir']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}ExPostFrozP", f"{epf['bootstrap_delta_ir_BAep']['p_value']:.3f}", "wp12_analysis.json")
        add(f"{prefix}ExPostFrozPlPct", f"{epf['placebo_delta_ir_BAep']['percentile']:.1f}", "wp12_analysis.json")
        add(f"{prefix}ExPostFrozPlEmpP", f"{epf['placebo_delta_ir_BAep']['empirical_p']:.3f}", "wp12_analysis.json")
        add(f"{prefix}ExPostCentTurn", f"{epc['achieved_turnover']:.4f}", epc["cell_info"]["spec_id"])
        add(f"{prefix}ExPostCentIrA", f"{epc['cell_info']['ir_va']:+.3f}", epc["cell_info"]["spec_id"])
        add(f"{prefix}ExPostCentDir", f"{epc['bootstrap_delta_ir_BAep']['delta_ir']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}ExPostCentPlMean", f"{epc['placebo_delta_ir_BAep']['mean']:+.3f}", "wp12_analysis.json")
        add(f"{prefix}ExPostCentPlPct", f"{epc['placebo_delta_ir_BAep']['percentile']:.1f}", "wp12_analysis.json")
        add(f"{prefix}ExPostCentPlEmpP", f"{epc['placebo_delta_ir_BAep']['empirical_p']:.3f}", "wp12_analysis.json")

    # Quarterly exact power macros (WP12.6)
    qp = wp12["quarterly_power"]
    add("QtrPowerSd", f"{qp['placebo_sd']:.3f}", "wp12_analysis.json")
    add("QtrPowerHigh", f"{100.0 * qp['power_at_0_44']:.1f}", "wp12_analysis.json")
    add("QtrPowerHalf", f"{100.0 * qp['power_at_0_22']:.1f}", "wp12_analysis.json")
    add("QtrPowerMde", f"{qp['min_detectable_effect_80pct']:+.2f}", "wp12_analysis.json")

    # BACKWARD extras: cost sensitivity, crash, concentration
    add("BwCostTwentyFiveDir", f"{bw['cost_sensitivity']['25bp']['delta_ir_BA']:+.3f}", "confirm_BACKWARD.json")
    add("BwCostFiftyDir", f"{bw['cost_sensitivity']['50bp']['delta_ir_BA']:+.3f}", "confirm_BACKWARD.json")
    add("BwCostFiftyIrB", f"{bw['cost_sensitivity']['50bp']['ir_va_B']:+.3f}", "confirm_BACKWARD.json")
    add("BwExCrashDir", f"{bw['crash_analysis']['delta_ir_BA_ex_crash']:+.3f}", "confirm_BACKWARD.json")
    add("RtExCrashDir", f"{rt['crash_analysis']['delta_ir_BA_ex_crash']:+.3f}", "confirm_RETEST.json")
    add("RtExCrashIrB", f"{rt['crash_analysis']['ir_va_B_ex_crash']:+.3f}", "confirm_RETEST.json")
    add("RtTopFiveShareB", f"{100.0 * rt['cells']['B']['concentration']['top_5pct_share']:.1f}", rt["cells"]["B"]["spec_id"])
    add("RtExTwentyTwentyIrB", f"{rt['cells']['B']['concentration']['ir_va_ex_2020']:+.3f}", rt["cells"]["B"]["spec_id"])
    add("BwTopFiveShareB", f"{100.0 * bw['cells']['B']['concentration']['top_5pct_share']:.1f}", bw["cells"]["B"]["spec_id"])

    covid_ep = [ep for ep in rt["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("2020")][0]
    add("RtCovidVaA", f"{covid_ep['va_bps_by_cell']['A']:+.1f}", "confirm_RETEST.json")
    add("RtCovidVaB", f"{covid_ep['va_bps_by_cell']['B']:+.1f}", "confirm_RETEST.json")
    ep74 = [ep for ep in bw["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("1974")][0]
    ep87 = [ep for ep in bw["crash_analysis"]["episodes_in_window"] if ep["start"].startswith("1987")][0]
    add("BwCrashSeventyFourA", f"{ep74['va_bps_by_cell']['A']:+,.1f}", "confirm_BACKWARD.json")
    add("BwCrashSeventyFourB", f"{ep74['va_bps_by_cell']['B']:+.1f}", "confirm_BACKWARD.json")
    add("BwCrashEightySevenA", f"{ep87['va_bps_by_cell']['A']:+.1f}", "confirm_BACKWARD.json")
    add("BwCrashEightySevenB", f"{ep87['va_bps_by_cell']['B']:+.1f}", "confirm_BACKWARD.json")

    rob_bw_idx = rob[rob["window"] == "BACKWARD"].set_index("variant")
    add("BwRobSbmDir", f"{rob_bw_idx.loc['sbm25_K3', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["sbm25_K3", "spec_id_B"])
    add("BwRobSbmP", f"{rob_bw_idx.loc['sbm25_K3', 'p_value']:.3f}", rob_bw_idx.loc["sbm25_K3", "spec_id_B"])
    add("BwRobHFiveDir", f"{rob_bw_idx.loc['horizon_h5', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["horizon_h5", "spec_id_B"])
    add("BwRobHTwentyOneDir", f"{rob_bw_idx.loc['horizon_h21', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["horizon_h21", "spec_id_B"])
    add("BwRobEconDir", f"{rob_bw_idx.loc['econ_ff5_mom', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["econ_ff5_mom", "spec_id_B"])
    add("BwRobEconP", f"{rob_bw_idx.loc['econ_ff5_mom', 'p_value']:.3f}", rob_bw_idx.loc["econ_ff5_mom", "spec_id_B"])
    add("BwRobUFourNineDir", f"{rob_bw_idx.loc['u49_K4', 'delta_ir_BA']:+.3f}", rob_bw_idx.loc["u49_K4", "spec_id_B"])
    add("BwRobUFourNineP", f"{rob_bw_idx.loc['u49_K4', 'p_value']:.3f}", rob_bw_idx.loc["u49_K4", "spec_id_B"])

    for prefix, wname in (("Bw", "BACKWARD"), ("Rt", "RETEST")):
        sub = rob[rob["window"] == wname]
        add(f"{prefix}RobN", str(len(sub)), "robustness_summary.csv")
        add(f"{prefix}RobNPos", str(int((sub["delta_ir_BA"] > 0).sum())), "robustness_summary.csv")
        add(f"{prefix}RobNSig", str(int((sub["p_value"] < 0.05).sum())), "robustness_summary.csv")
        add(f"{prefix}RobMedianDir", f"{sub['delta_ir_BA'].median():+.3f}", "robustness_summary.csv")
        add(f"{prefix}RobMinDir", f"{sub['delta_ir_BA'].min():+.3f}", "robustness_summary.csv")
        add(f"{prefix}RobMaxDir", f"{sub['delta_ir_BA'].max():+.3f}", "robustness_summary.csv")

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

    (V3_DIR / "numbers_payload.json").write_text(json.dumps(p, indent=2))
    macros = collect_macros_from_v3(V3_DIR)
    write_numbers_tex(macros, REP_DIR / "numbers.tex")
    print(f"Wrote {len(macros)} macros -> {REP_DIR / 'numbers.tex'}")

    # =========================================================================
    # Auto-generate compact, zero-overflow LaTeX tables
    # =========================================================================
    model_names = {
        "ridge": "Ridge (primary)",
        "lstm": "LSTM (3 seeds)",
        "patch_itransformer": "PatchTST--iTrans.",
        "sys1_dist": "System-One 7-Bin",
        "df_bl": "DF-BL",
        "ts_jepa": "TS-JEPA$^{\\dagger}$",
        "chronos_bolt_small": "Chronos-Bolt$^{\\dagger}$",
    }

    # Exhibit 1: Forecast tests against BOTH zero and causal historical mean + cross-sectional asset IC
    t1_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Quarterly ($h=63$) Out-of-Sample Forecast Accuracy and Cross-Sectional Ranking Power}",
        "\\label{tab:forecasts}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{@{}l rrrrr rrr@{}}",
        "\\toprule",
        " & \\multicolumn{5}{c}{Asset targets (30 industries)} & \\multicolumn{3}{c}{Factor targets ($K=3$)} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}",
        "Forecaster & $R^2_0$ (\\%) & $p_0$ & $R^2_{\\text{HM}}$ (\\%) & $p_{\\text{HM}}$ & $\\text{IC}_{\\text{CS}}$ ($t$) & $R^2_0$ (\\%) & $R^2_{\\text{HM}}$ (\\%) & $p_{\\text{HM}}$ \\\\",
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textit{Panel A: BACKWARD (1965--1999, 139 quarters, confirmatory)}} \\\\",
    ]
    for w_idx, (wobj, w12obj) in enumerate(((bw, bw12), (rt, rt12))):
        if w_idx == 1:
            t1_lines += [
                "\\midrule",
                "\\multicolumn{9}{@{}l}{\\textit{Panel B: RETEST (2010--2024, 59 quarters, exploratory re-test)}} \\\\",
            ]
        for m in ("ridge", "lstm", "patch_itransformer", "sys1_dist", "df_bl", "ts_jepa", "chronos_bolt_small"):
            fa_z = wobj["forecast_tests"]["asset"] if m == "ridge" else wobj["secondary_forecasters"][m]["forecast"]["asset"]
            ff_z = wobj["forecast_tests"]["factor"] if m == "ridge" else wobj["secondary_forecasters"][m]["forecast"]["factor"]
            fw12 = w12obj["forecasts_wp12"][m]
            cs = fw12["asset_cs_ic"]
            t1_lines.append(
                f"{model_names[m]} & {fa_z['oos_r2_pct']:+.2f} & {_fmt_p(fa_z['cw_p_clustered'])} & "
                f"{fw12['asset_r2_hm_pct']:+.2f} & {_fmt_p(fw12['asset_cw_p_hm'])} & "
                f"{cs['mean']:+.3f} ({cs['t_stat']:+.2f}) & "
                f"{ff_z['oos_r2_pct']:+.2f} & {fw12['factor_r2_hm_pct']:+.2f} & {_fmt_p(fw12['factor_cw_p_hm'])} \\\\"
            )
    t1_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Out-of-sample $R^2$ and one-sided date-clustered Clark--West $p$-values are reported against the pre-registered zero benchmark ($R^2_0, p_0$) and a causal expanding historical mean of non-overlapping returns accumulated since January 1955 ($R^2_{\\text{HM}}, p_{\\text{HM}}$; \\citealp{WelchGoyal2008}). $\\text{IC}_{\\text{CS}}$ is the mean per-quarter cross-sectional correlation across 30 industries ($t$-statistic in parentheses). Italic lines denote panel headers. $^{\\dagger}$TS-JEPA and Chronos-Bolt carry no weight in \\textsc{BACKWARD} claims. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 2: Confirmatory portfolio results (single-spec_id verified)
    cell_labels = {
        "A": "Cell A (asset views)",
        "B": "Cell B (factor views)",
        "C": "Cell C (asset $\\to$ factor)",
        "D": "Cell D (factor $\\to$ asset)",
        "A_star": "Control $A^*$ (ex-ante turn.)",
        "A_dof": "Control $A_{\\text{DoF}}$ (ex-ante DoF)",
    }
    t2_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Confirmatory Portfolio Value Added Under the Frozen Quarterly Ridge Pipeline}",
        "\\label{tab:portfolio}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}l rrrrr rrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{5}{c}{\\textsc{BACKWARD} (1965--1999, 139 qtrs)} & \\multicolumn{5}{c}{\\textsc{RETEST} (2010--2024, 59 qtrs)} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        "Cell & Shp. & IR(VA) & VA & Turn. & DoF & Shp. & IR(VA) & VA & Turn. & DoF \\\\",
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
        f"$\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-\\mathrm{{A}})$ (obs / pl.) & \\multicolumn{{5}}{{c}}{{{bw['contrasts_bootstrap']['delta_ir_BA']['delta_ir']:+.3f} [{bw['contrasts_bootstrap']['delta_ir_BA']['ci_low']:+.2f}, {bw['contrasts_bootstrap']['delta_ir_BA']['ci_high']:+.2f}] / {bw['placebo']['delta_ir_BA']['mean']:+.3f} ({bw['placebo']['delta_ir_BA']['percentile']:.1f}\\%)}} & "
        f"\\multicolumn{{5}}{{c}}{{{rt['contrasts_bootstrap']['delta_ir_BA']['delta_ir']:+.3f} [{rt['contrasts_bootstrap']['delta_ir_BA']['ci_low']:+.2f}, {rt['contrasts_bootstrap']['delta_ir_BA']['ci_high']:+.2f}] / {rt['placebo']['delta_ir_BA']['mean']:+.3f} ({rt['placebo']['delta_ir_BA']['percentile']:.1f}\\%)}} \\\\",
        f"$\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-A^*)$ (obs / pl.) & \\multicolumn{{5}}{{c}}{{{bw['contrasts_bootstrap']['delta_ir_BAstar']['delta_ir']:+.3f} [{bw['contrasts_bootstrap']['delta_ir_BAstar']['ci_low']:+.2f}, {bw['contrasts_bootstrap']['delta_ir_BAstar']['ci_high']:+.2f}] / {bw['placebo']['delta_ir_BAstar']['mean']:+.3f} ({bw['placebo']['delta_ir_BAstar']['percentile']:.1f}\\%)}} & "
        f"\\multicolumn{{5}}{{c}}{{{rt['contrasts_bootstrap']['delta_ir_BAstar']['delta_ir']:+.3f} [{rt['contrasts_bootstrap']['delta_ir_BAstar']['ci_low']:+.2f}, {rt['contrasts_bootstrap']['delta_ir_BAstar']['ci_high']:+.2f}] / {rt['placebo']['delta_ir_BAstar']['mean']:+.3f} ({rt['placebo']['delta_ir_BAstar']['percentile']:.1f}\\%)}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Net value added (VA, in bps/yr) and its annualised information ratio IR(VA) are measured net of 10 bp one-way trading costs relative to each cell's neutral control ($Q = P\\Pi$). Shp.\\ is net annualised Sharpe ratio; Turn.\\ is mean one-way quarterly turnover; DoF is posterior effective degrees of freedom. Contrast rows show observed $\\Delta\\mathrm{IR}$ with 95\\% stationary-bootstrap bounds, followed by the circular-shift placebo mean and observed percentile. Ex-ante controls $A^*$ and $A_{\\text{DoF}}$ use $\\Omega$ scales frozen on 2000--2009; ex-post turnover-matched controls appear in Exhibit~\\ref{tab:matched}. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 4: Clean journal-formatted pre-registered decision table
    t2b_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pre-Registered Confirmatory Decision Scorecard on \\textsc{BACKWARD} (1965--1999)}",
        "\\label{tab:verdict}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}ll r r l@{}}",
        "\\toprule",
        "Test & Pre-registered decision criterion & Observed & Threshold & Result \\\\",
        "\\midrule",
        f"H0-F (forecast skill) & Date-clustered CW $p < 0.05$ (asset \\& factor) & $p={bw['forecast_tests']['asset']['cw_p_clustered']:.4f},\\ {bw['forecast_tests']['factor']['cw_p_clustered']:.4f}$ & $p < 0.05$ & Pass \\\\",
        f"H1 (primary contrast) & $\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-\\mathrm{{A}}) >$ placebo 95th pct (137 shifts) & ${bw['placebo']['delta_ir_BA']['observed']:+.3f}$ (pct {bw['placebo']['delta_ir_BA']['percentile']:.1f}\\%) & ${bw['placebo']['delta_ir_BA']['p95']:+.3f}$ & Fail \\\\",
        f"H1-C (matched control) & $\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-A^*) >$ placebo 95th pct (137 shifts) & ${bw['placebo']['delta_ir_BAstar']['observed']:+.3f}$ (pct {bw['placebo']['delta_ir_BAstar']['percentile']:.1f}\\%) & ${bw['placebo']['delta_ir_BAstar']['p95']:+.3f}$ & Fail \\\\",
        f"H1b (Cell A timing) & Cell A $\\mathrm{{IR}}(\\mathrm{{VA}}) >$ placebo 95th pct & ${bw['placebo']['ir_va_A']['observed']:+.3f}$ ($p_{{\\text{{emp}}}}={bw['placebo']['ir_va_A']['empirical_p']:.3f}$) & ${bw['placebo']['ir_va_A']['p95']:+.3f}$ & Fail \\\\",
        f"H1b (Cell B timing) & Cell B $\\mathrm{{IR}}(\\mathrm{{VA}}) >$ placebo 95th pct & ${bw['placebo']['ir_va_B']['observed']:+.3f}$ ($p_{{\\text{{emp}}}}={bw['placebo']['ir_va_B']['empirical_p']:.3f}$) & ${bw['placebo']['ir_va_B']['p95']:+.3f}$ & Fail \\\\",
        f"Sub-period check & $\\Delta\\mathrm{{IR}} >$ placebo mean in $\\ge 2$ of 3 eras & 1 of 3 eras & $\\ge 2$ of 3 & Fail \\\\",
        f"Leave-one-year-out & Minimum annual $\\Delta\\mathrm{{IR}} >$ placebo median & $-0.066$ & ${bw['placebo']['delta_ir_BA']['p50']:+.3f}$ & Fail \\\\",
        f"Ex-crash check & $\\Delta\\mathrm{{IR}}(\\mathrm{{B}}-\\mathrm{{A}}) > 0$ excluding crash windows & ${bw['crash_analysis']['delta_ir_BA_ex_crash']:+.3f}$ & $> 0.000$ & Pass \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Results evaluate the frozen quarterly Ridge pipeline (configuration SHA-256 \\texttt{\\FreezeShaShort}\\ldots) on the untouched 1965--1999 pre-sample window. Raw automated script output is archived in the replication repository. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 6: Corrected Fundamental-Law Breadth + Beta-Timing VA Decomposition
    t3_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Fundamental-Law Breadth and Market Beta-Timing Decomposition}",
        "\\label{tab:fundlaw}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}l rrrrr rrrr@{}}",
        "\\toprule",
        "Cell & Post. IC & TC & BR & DoF & $|\\Delta\\beta|$ & $\\text{VA}_{\\beta}$ & $\\text{IR}_{\\beta}$ & $\\text{VA}_{\\text{res}}$ & $\\text{IR}_{\\text{res}}$ \\\\",
        "\\midrule",
        "\\multicolumn{10}{@{}l}{\\textit{Panel A: BACKWARD (1965--1999, confirmatory)}} \\\\",
    ]
    for w_idx, (wobj, w12obj) in enumerate(((bw, bw12), (rt, rt12))):
        if w_idx == 1:
            t3_lines += [
                "\\midrule",
                "\\multicolumn{10}{@{}l}{\\textit{Panel B: RETEST (2010--2024, exploratory re-test)}} \\\\",
            ]
        for c in ("A", "B", "C", "D", "A_star", "A_dof"):
            fl = wobj["fundamental_law"][c]
            bc = w12obj["breadth_corrected"][c]
            bd = w12obj["beta_timing_decomposition"][c]
            t3_lines.append(
                f"{cell_labels[c]} & {fl['posterior_ic']:+.3f} & {fl['transfer_coef']:+.3f} & "
                f"{bc['breadth_yr_corrected']:.1f} & {bc['eff_dof_shrinkage']:.3f} & "
                f"{bd['mean_abs_active_beta']:.3f} & {bd['beta_timing_bps_yr']:+.1f} & "
                f"{bd['beta_timing_ir']:+.3f} & {bd['resid_net_bps_yr']:+.1f} & {bd['resid_net_ir']:+.3f} \\\\"
            )
    t3_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Annualised breadth (BR, bets/yr) equals independent views $\\times 4$: $12.0$ for three orthogonal factors, and average 30-industry correlation effective rank $N_{\\text{eff}}\\times 4 = 10.8$ (\\textsc{BACKWARD}) or $10.2$ (\\textsc{RETEST}) for asset views. Posterior effective degrees of freedom (DoF) measure Bayesian view shrinkage separately. Realised VA is split into market beta timing ($\\text{VA}_{\\beta}$, bps/yr, equal to $\\Delta\\beta_t \\cdot r_{\\text{mkt},t+1}$) and beta-neutral net residual VA ($\\text{VA}_{\\text{res}}$, bps/yr) with corresponding annualised IRs. Italic lines denote panel headers. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 7: Matched-centring & Ex-post turnover-matched controls
    t4_mc_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Post-Freeze Matched-Centring and Ex-Post Turnover-Matched Comparisons}",
        "\\label{tab:matched}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{@{}l rrr rrr r@{}}",
        "\\toprule",
        "Comparison & Turn.$_A$ & Turn.$_B$ & $\\mathrm{IR}_A$ & $\\mathrm{IR}_B$ & $\\Delta\\mathrm{IR}$ ($p_{\\text{boot}}$) & Pl.\\ mean & Pl.\\ pct ($p_{\\text{emp}}$) \\\\",
        "\\midrule",
        "\\multicolumn{8}{@{}l}{\\textit{Panel A: BACKWARD (1965--1999, 137 circular shifts)}} \\\\",
    ]
    for w_idx, w12obj in enumerate((bw12, rt12)):
        if w_idx == 1:
            t4_mc_lines += [
                "\\midrule",
                "\\multicolumn{8}{@{}l}{\\textit{Panel B: RETEST (2010--2024, 57 circular shifts)}} \\\\",
            ]
        mc = w12obj["matched_centring"]
        ep = w12obj["expost_turnover_controls"]
        b_ref_ir = mc["both_centered_k0"]["cell_B"]["ir_va"]
        b_ref_turn = mc["both_centered_k0"]["cell_B"]["mean_turnover"]
        rows_mc = [
            ("Both centered ($\\kappa=0$, slope shrink)", mc["both_centered_k0"]["cell_A"]["mean_turnover"],
             mc["both_centered_k0"]["cell_B"]["mean_turnover"], mc["both_centered_k0"]["cell_A"]["ir_va"],
             mc["both_centered_k0"]["cell_B"]["ir_va"], mc["both_centered_k0"]["bootstrap_delta_ir"]["delta_ir"],
             mc["both_centered_k0"]["bootstrap_delta_ir"]["p_value"],
             mc["both_centered_k0"]["placebo_delta_ir_BA"]["mean"],
             mc["both_centered_k0"]["placebo_delta_ir_BA"]["percentile"],
             mc["both_centered_k0"]["placebo_delta_ir_BA"]["empirical_p"]),
            ("Both centered ($\\kappa=1.0c$)", mc["both_centered_k1"]["cell_A"]["mean_turnover"],
             mc["both_centered_k1"]["cell_B"]["mean_turnover"], mc["both_centered_k1"]["cell_A"]["ir_va"],
             mc["both_centered_k1"]["cell_B"]["ir_va"], mc["both_centered_k1"]["bootstrap_delta_ir"]["delta_ir"],
             mc["both_centered_k1"]["bootstrap_delta_ir"]["p_value"], None, None, None),
            ("Both uncentered ($\\kappa=1.0c$)", mc["both_uncentered_k1"]["cell_A"]["mean_turnover"],
             mc["both_uncentered_k1"]["cell_B"]["mean_turnover"], mc["both_uncentered_k1"]["cell_A"]["ir_va"],
             mc["both_uncentered_k1"]["cell_B"]["ir_va"], mc["both_uncentered_k1"]["bootstrap_delta_ir"]["delta_ir"],
             mc["both_uncentered_k1"]["bootstrap_delta_ir"]["p_value"], None, None, None),
            ("Ex-post $A^*_{\\text{ex-post}}$ (frozen A flags)", ep["frozen_A_flags"]["achieved_turnover"],
             b_ref_turn, ep["frozen_A_flags"]["cell_info"]["ir_va"], b_ref_ir,
             ep["frozen_A_flags"]["bootstrap_delta_ir_BAep"]["delta_ir"],
             ep["frozen_A_flags"]["bootstrap_delta_ir_BAep"]["p_value"],
             ep["frozen_A_flags"]["placebo_delta_ir_BAep"]["mean"],
             ep["frozen_A_flags"]["placebo_delta_ir_BAep"]["percentile"],
             ep["frozen_A_flags"]["placebo_delta_ir_BAep"]["empirical_p"]),
            ("Ex-post $A^*_{\\text{ex-post}}$ (centered A flags)", ep["centered_A_flags"]["achieved_turnover"],
             b_ref_turn, ep["centered_A_flags"]["cell_info"]["ir_va"], b_ref_ir,
             ep["centered_A_flags"]["bootstrap_delta_ir_BAep"]["delta_ir"],
             ep["centered_A_flags"]["bootstrap_delta_ir_BAep"]["p_value"],
             ep["centered_A_flags"]["placebo_delta_ir_BAep"]["mean"],
             ep["centered_A_flags"]["placebo_delta_ir_BAep"]["percentile"],
             ep["centered_A_flags"]["placebo_delta_ir_BAep"]["empirical_p"]),
        ]
        for lbl, ta, tb, ira, irb, dirv, pv, plm, plpct, plemp in rows_mc:
            plm_s = f"{plm:+.3f}" if plm is not None else "--"
            plp_s = f"{plpct:.1f}\\% ({plemp:.3f})" if plpct is not None else "--"
            t4_mc_lines.append(
                f"{lbl} & {ta:.3f} & {tb:.3f} & {ira:+.3f} & {irb:+.3f} & "
                f"{dirv:+.3f} ({pv:.3f}) & {plm_s} & {plp_s} \\\\"
            )
    t4_mc_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Exploratory post-freeze checks align view centring across Cell A (asset views) and Cell B (factor views) and bisect ex-post turnover-matched controls ($A^*_{\\text{ex-post}}$) within 1.5\\% of Cell B's realised turnover in each test sample. Matching centring removes the $+0.412$ zero-skill placebo head start on \\textsc{RETEST}. Italic lines denote panel headers. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 10 (Appendix): Full 38-row WP6 Robustness Table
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
    t_rob_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Full Robustness Sweep Across 19 Frozen-Pipeline Variants}",
        "\\label{tab:robustness}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{3.5pt}",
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
        t_rob_lines.append(
            f"{pretty_var[v]} & {rb['ir_va_A']:+.3f} & {rb['ir_va_B']:+.3f} & {rb['delta_ir_BA']:+.3f} & {rb['p_value']:.3f} & "
            f"{rr['ir_va_A']:+.3f} & {rr['ir_va_B']:+.3f} & {rr['delta_ir_BA']:+.3f} & {rr['p_value']:.3f} \\\\"
        )
    t_rob_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Each row varies one design choice around the frozen quarterly Ridge pipeline (49 industries begin July 1969; FF5 + Momentum begins July 1965). All two-sided $p$-values come from 10,000 stationary-bootstrap resamples matching the 95\\% percentile bounds. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    # Exhibit 11 (Appendix): Crash-window episodes
    t_cr_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Cumulative Value Added Across Market Crash and 26-Week Post-Trough Rebound Episodes}",
        "\\label{tab:crashes}",
        "\\fontsize{9}{10.8}\\selectfont",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{@{}lll r rrrr@{}}",
        "\\toprule",
        "Window & Episode & Trough & Min DD & Qtrs & VA$_A$ (bp) & VA$_B$ (bp) & VA$_D$ (bp) \\\\",
        "\\midrule",
    ]
    for wlbl, wobj in (("BACKWARD", bw), ("RETEST", rt)):
        for ep in wobj["crash_analysis"]["episodes_in_window"]:
            t_cr_lines.append(
                f"\\textsc{{{wlbl}}} & {ep['start'][:7]}--{ep['end'][:7]} & {ep['trough']} & "
                f"{100.0*ep['min_drawdown']:.1f}\\% & {ep['n_periods']} & "
                f"{ep['va_bps_by_cell']['A']:+.1f} & {ep['va_bps_by_cell']['B']:+.1f} & {ep['va_bps_by_cell']['D']:+.1f} \\\\"
            )
    t_cr_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\fontsize{9}{10.5}\\selectfont\\textit{Notes:} Crash episodes trigger whenever cumulative value-weighted market wealth falls at least 20\\% below its running 52-week high, extended 26 weeks past the trough. Cumulative value added is measured in basis points net of 10 bp one-way trading costs. \\textit{Source:} Authors' calculations using Kenneth R.\\ French Data Library and FRED (DTB3).\\end{minipage}",
        "\\end{table}",
    ]

    for fname, lines in (
        ("tab1_forecasts.tex", t1_lines),
        ("tab2_portfolio.tex", t2_lines),
        ("tab2b_verdict.tex", t2b_lines),
        ("tab3_fundlaw.tex", t3_lines),
        ("tab4_matched.tex", t4_mc_lines),
        ("tab5_robustness.tex", t_rob_lines),
        ("tab6_crashes.tex", t_cr_lines),
    ):
        (REP_DIR / fname).write_text(
            "% Auto-generated by build_v3_manuscript_inputs.py -- DO NOT EDIT BY HAND.\n"
            + plain_window_names("\n".join(lines)) + "\n"
        )
    print(f"Wrote 7 auto-generated JPM tables -> {REP_DIR}/tab1..tab6_*.tex")


if __name__ == "__main__":
    main()
