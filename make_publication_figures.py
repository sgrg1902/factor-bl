"""Generate publication-v2 300-DPI figures from ``results/tables/pub_tab*.csv``
and ``diag_transmission_summary.csv``."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 300,
})

C_A = "#3B6FB6"     # Cell A (industry baseline)
C_B = "#C85A32"     # Cell B (factor proposed)
C_CTRL = "#555555"  # Neutral-view control
C_ALT = "#2E8B57"   # Accent / positive


def fig01_transmission_waterfall():
    df = pd.read_csv(TABLES / "diag_transmission_summary.csv")
    df = df[df["model"] == "ridge"].copy()
    order = [
        ("0_M7_baseline", "M7\nBaseline"),
        ("1_fix_tau_omega", "Fix 1:\nΩ = MSE"),
        ("2_plus_center_pi", "Fix 2:\nCenter PΠ"),
        ("3_plus_drop_f1", "Fix 3:\nDrop F1"),
        ("4_plus_tc_hurdle", "Fix 4:\nL1 Hurdle"),
        ("6a_M7_zero_cost", "M7\n(0 bps)"),
        ("6b_fixed_zero_cost", "Fixed\n(0 bps)"),
    ]
    sub = df.set_index("stage").loc[[o[0] for o in order]]
    labels = [o[1] for o in order]
    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax1.bar(x - w / 2, sub["sharpe_A"], width=w, color=C_A, label="Cell A (industry views)")
    ax1.bar(x + w / 2, sub["sharpe_B"], width=w, color=C_B, label="Cell B (factor views)")
    ax1.axhline(float(sub["ctrl_sharpe_B"].median()), color=C_CTRL, ls="--", lw=1.2,
                label="Neutral-view control (~0.85)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Annualised Net Sharpe Ratio")
    ax1.set_title("(a) Net Sharpe Recovery Across Transmission Repairs")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    colors = [C_ALT if v > 0 else "#9E3B3B" for v in sub["delta_ir_B_minus_A"]]
    bars = ax2.bar(x, sub["delta_ir_B_minus_A"], width=0.55, color=colors, alpha=0.88)
    yerr_lo = np.maximum(0, sub["delta_ir_B_minus_A"] - sub["ci_low"])
    yerr_hi = np.maximum(0, sub["ci_high"] - sub["delta_ir_B_minus_A"])
    ax2.errorbar(x, sub["delta_ir_B_minus_A"], yerr=[yerr_lo, yerr_hi],
                 fmt="none", ecolor="#222222", capsize=3, lw=1.0)
    ax2.axhline(0.0, color="#222222", lw=0.9)
    for i, (val, pv) in enumerate(zip(sub["delta_ir_B_minus_A"], sub["p_value"])):
        star = "*" if pv < 0.05 else ""
        ax2.text(i, val + (0.04 if val >= 0 else -0.09), f"{val:+.2f}{star}",
                 ha="center", fontsize=8, fontweight="bold" if star else "normal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("ΔIR (Cell B − Cell A) with 95% Bootstrap CI")
    ax2.set_title("(b) Structure + Target Advantage ΔIR(B − A)")

    fig.tight_layout()
    fig.savefig(FIGS / "pub_fig01_transmission_waterfall.png", bbox_inches="tight")
    plt.close(fig)


def fig02_model_frontier():
    fc = pd.read_csv(TABLES / "pub_tab01_models_forecast.csv")
    pf = pd.read_csv(TABLES / "pub_tab02_models_portfolio.csv")
    ch_fc_p = TABLES / "pub_tab07_chronos_forecast.csv"
    ch_pf_p = TABLES / "pub_tab07b_chronos_portfolio.csv"
    if ch_fc_p.exists() and ch_pf_p.exists():
        fc = pd.concat([fc, pd.read_csv(ch_fc_p)], ignore_index=True)
        pf = pd.concat([pf, pd.read_csv(ch_pf_p)], ignore_index=True)

    models = ["ridge", "ts_jepa", "sys1_dist", "patch_itransformer", "df_bl", "chronos_bolt_small"]
    pretty = {
        "ridge": "Ridge\n(Linear)",
        "ts_jepa": "Pre-2000\nTS-JEPA",
        "sys1_dist": "System-One\n7-Bin",
        "patch_itransformer": "Patch-\niTransf.",
        "df_bl": "Decision-\nFocused BL",
        "chronos_bolt_small": "Chronos-Bolt\n(Zero-Shot)",
    }
    models = [m for m in models if m in set(fc["model"])]
    x = np.arange(len(models))
    w = 0.36

    r2_a = [float(fc[(fc["model"] == m) & (fc["target"] == "asset")]["oos_r2_pct"].iloc[0]) for m in models]
    r2_f = [float(fc[(fc["model"] == m) & (fc["target"] == "factor")]["oos_r2_pct"].iloc[0]) for m in models]

    s1_b, s2_b = [], []
    for m in models:
        tag_m = "chronos_bolt" if m == "chronos_bolt_small" else m
        r1 = pf[pf["spec"] == f"{tag_m}|M7_baseline"]["sharpe_B"]
        r2_key = f"{tag_m}|S2_native_h0" if m == "chronos_bolt_small" else f"{tag_m}|S2_repaired_h0.25"
        r2 = pf[pf["spec"] == r2_key]["sharpe_B"]
        s1_b.append(float(r1.iloc[0]) if len(r1) else np.nan)
        s2_b.append(float(r2.iloc[0]) if len(r2) else np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4))
    # Clip extreme negative R2 for clean visual scale while annotating exact values
    r2_a_plot = [max(v, -3.0) for v in r2_a]
    r2_f_plot = [max(v, -3.0) for v in r2_f]
    ax1.bar(x - w / 2, r2_a_plot, width=w, color=C_A, label="Asset target (30 ind.)")
    ax1.bar(x + w / 2, r2_f_plot, width=w, color=C_B, label="Factor target (K=3)")
    for i, (va, vf) in enumerate(zip(r2_a, r2_f)):
        if va < -3.0:
            ax1.text(i - w / 2, -2.85, f"{va:.0f}%", ha="center", va="bottom", fontsize=7, color="white", fontweight="bold")
        if vf < -3.0:
            ax1.text(i + w / 2, -2.85, f"{vf:.0f}%", ha="center", va="bottom", fontsize=7, color="white", fontweight="bold")
    ax1.axhline(0.0, color="#222222", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([pretty[m] for m in models], fontsize=8.0)
    ax1.set_ylabel("Out-of-Sample R² (%, clipped at -3%)")
    ax1.set_title("(a) Weekly Out-of-Sample Forecast Skill (2010–2024)")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper right")

    ax2.bar(x - w / 2, s1_b, width=w, color="#8C8C8C", label="Stage I: M7 Baseline (Cell B)")
    ax2.bar(x + w / 2, s2_b, width=w, color=C_ALT, label="Stage II: Repaired BL (Cell B)")
    ax2.axhline(0.85, color=C_CTRL, ls="--", lw=1.2, label="Neutral-view control (~0.85)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([pretty[m] for m in models], fontsize=8.0)
    ax2.set_ylabel("Annualised Net Sharpe Ratio")
    ax2.set_title("(b) Portfolio Sharpe: Stage I (Broken) vs. Stage II (Repaired)")
    ax2.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGS / "pub_fig02_model_frontier.png", bbox_inches="tight")
    plt.close(fig)


def fig03_horizon_and_cost():
    hor = pd.read_csv(TABLES / "pub_tab04_horizon_ladder.csv")
    rob = pd.read_csv(TABLES / "pub_tab05_robustness.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))

    # Panel (a): Ridge horizon ladder h in {5, 21, 63}
    hs = [5, 21, 63]
    lbls = ["Weekly\n(h=5d)", "Monthly\n(h=21d)", "Quarterly\n(h=63d)"]
    m7_b = [float(hor[hor["spec"] == f"ridge|h{h}_M7"]["sharpe_B"].iloc[0]) for h in hs]
    s2_a = [float(hor[hor["spec"] == f"ridge|h{h}_S2_h0.25"]["sharpe_A"].iloc[0]) for h in hs]
    s2_b = [float(hor[hor["spec"] == f"ridge|h{h}_S2_h0.25"]["sharpe_B"].iloc[0]) for h in hs]
    ctrl = [float(hor[hor["spec"] == f"ridge|h{h}_S2_h0.25"]["ctrl_sharpe"].iloc[0]) for h in hs]

    x = np.arange(len(hs))
    w = 0.25
    ax1.bar(x - w, m7_b, width=w, color="#999999", label="M7 Baseline (Cell B)")
    ax1.bar(x, s2_a, width=w, color=C_A, label="Stage II Repaired (Cell A)")
    ax1.bar(x + w, s2_b, width=w, color=C_B, label="Stage II Repaired (Cell B)")
    ax1.plot(x, ctrl, "k--o", lw=1.2, ms=4, label="Neutral-view control")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls)
    ax1.set_ylabel("Annualised Net Sharpe Ratio")
    ax1.set_title("(a) Rebalancing Horizon Ladder (Ridge, 10 bps/side)")
    ax1.legend(frameon=False, fontsize=8.2, loc="lower right")

    # Panel (b): Cost break-even curve
    costs = [0, 5, 10, 20, 30]
    sub_c = [rob[rob["spec"] == f"ridge|cost_{c}bp"].iloc[0] for c in costs]
    ax2.plot(costs, [r["sharpe_A"] for r in sub_c], "-o", color=C_A, lw=1.8, label="Cell A (industry views)")
    ax2.plot(costs, [r["sharpe_B"] for r in sub_c], "-s", color=C_B, lw=1.8, label="Cell B (factor views)")
    ax2.plot(costs, [r["ctrl_sharpe"] for r in sub_c], "--", color=C_CTRL, lw=1.3, label="Neutral-view control")
    ax2.set_xlabel("One-Way Transaction Cost (bps)")
    ax2.set_ylabel("Annualised Net Sharpe Ratio")
    ax2.set_title("(b) Transaction-Cost Break-Even Curve (Stage II Repaired)")
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGS / "pub_fig03_horizon_and_cost.png", bbox_inches="tight")
    plt.close(fig)


def fig04_econ_vs_pca_and_universes():
    econ = pd.read_csv(TABLES / "pub_tab03_economic_factors.csv")
    pf = pd.read_csv(TABLES / "pub_tab02_models_portfolio.csv")
    rob = pd.read_csv(TABLES / "pub_tab05_robustness.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel (a): PCA drop-F1 vs Economic FF5+Mom (h=5, S2_h0.25)
    ms = ["ridge", "sys1_dist", "df_bl"]
    x = np.arange(len(ms))
    w = 0.35
    pca_b = [float(pf[pf["spec"] == f"{m}|S2_repaired_h0.25"]["sharpe_B"].iloc[0]) for m in ms]
    eco_b = [float(econ[econ["spec"] == f"{m}|econ5_S2_h0.25"]["sharpe_B"].iloc[0]) for m in ms]
    ax1.bar(x - w / 2, pca_b, width=w, color=C_B, label="PCA Cross-Sectional (F2, F3)")
    ax1.bar(x + w / 2, eco_b, width=w, color=C_ALT, label="Economic Mimicking (FF5 + Mom)")
    ax1.axhline(0.85, color=C_CTRL, ls="--", lw=1.2, label="Neutral-view control (~0.85)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Ridge", "System-One\n7-Bin", "Decision-\nFocused BL"])
    ax1.set_ylabel("Cell B Annualised Net Sharpe")
    ax1.set_title("(a) Statistical PCA vs. Economic Factor Basis (FF5+Mom)")
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")

    # Panel (b): Universe generalisation (30 ind, 49 ind, 25 Size-BM at h=21)
    hor = pd.read_csv(TABLES / "pub_tab04_horizon_ladder.csv")
    u_lbls = ["30 Ind.\n(K=3)", "49 Ind.\n(K=4)", "25 Size-BM\n(K=3)"]
    u_m7 = [
        float(hor[hor["spec"] == "ridge|h21_M7"]["sharpe_B"].iloc[0]),
        float(rob[rob["spec"] == "ridge|u49_K4_h21_M7"]["sharpe_B"].iloc[0]),
        float(rob[rob["spec"] == "ridge|sbm25_K3_h21_M7"]["sharpe_B"].iloc[0]),
    ]
    u_s2 = [
        float(hor[hor["spec"] == "ridge|h21_S2_h0.25"]["sharpe_B"].iloc[0]),
        float(rob[rob["spec"] == "ridge|u49_K4_h21_S2"]["sharpe_B"].iloc[0]),
        float(rob[rob["spec"] == "ridge|sbm25_K3_h21_S2"]["sharpe_B"].iloc[0]),
    ]
    u_ctrl = [
        float(hor[hor["spec"] == "ridge|h21_S2_h0.25"]["ctrl_sharpe"].iloc[0]),
        float(rob[rob["spec"] == "ridge|u49_K4_h21_S2"]["ctrl_sharpe"].iloc[0]),
        float(rob[rob["spec"] == "ridge|sbm25_K3_h21_S2"]["ctrl_sharpe"].iloc[0]),
    ]
    xu = np.arange(len(u_lbls))
    ax2.bar(xu - w / 2, u_m7, width=w, color="#999999", label="Stage I: M7 Baseline (Cell B)")
    ax2.bar(xu + w / 2, u_s2, width=w, color=C_B, label="Stage II: Repaired BL (Cell B)")
    ax2.plot(xu, u_ctrl, "k--o", lw=1.2, ms=4, label="Neutral-view control")
    ax2.set_xticks(xu)
    ax2.set_xticklabels(u_lbls)
    ax2.set_ylabel("Annualised Net Sharpe Ratio (Monthly h=21)")
    ax2.set_title("(b) Cross-Universe Generalisation (2010–2024)")
    ax2.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGS / "pub_fig04_econ_and_universes.png", bbox_inches="tight")
    plt.close(fig)


def fig05_track2_system1_vs_llm():
    live_p = TABLES / "pub_tab06b_track2_live_openrouter.csv"
    df = pd.read_csv(live_p)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3))

    groups = [
        ("google/gemini-2.5-flash-lite", "Factor views (K=2 drop-F1, Cell B)", "Gemini 2.5\nFlash Lite\n(Factor)"),
        ("openai/gpt-4o-mini", "Factor views (K=2 drop-F1, Cell B)", "GPT-4o-mini\n(Factor)"),
        ("google/gemini-4-hydrogen", "Factor views (K=2 drop-F1, Cell B)", "Gemini 4\nHydrogen\n(Factor)"),
        ("google/gemini-2.5-flash-lite", "Asset views (N=30, Cell A)", "Gemini 2.5\nFlash Lite\n(30 Assets)"),
        ("openai/gpt-4o-mini", "Asset views (N=30, Cell A)", "GPT-4o-mini\n(30 Assets)"),
    ]
    x = np.arange(len(groups))
    w = 0.36
    s1_ece, mc_ece, s1_dof, mc_dof, lbls = [], [], [], [], []
    for mod, arm, lbl in groups:
        sub = df[(df["model"] == mod) & (df["view_arm"] == arm)]
        r_s1 = sub[sub["paradigm"].str.startswith("Single-Pass")].iloc[0]
        r_mc = sub[sub["paradigm"].str.startswith("Generative")].iloc[0]
        s1_ece.append(float(r_s1["ece"]))
        mc_ece.append(float(r_mc["ece"]))
        s1_dof.append(float(r_s1["bl_eff_dof"]))
        mc_dof.append(float(r_mc["bl_eff_dof"]))
        lbls.append(lbl)

    ax1.bar(x - w / 2, s1_ece, width=w, color=C_ALT, label="Single-Pass 7-Bucket (System-One style)")
    ax1.bar(x + w / 2, mc_ece, width=w, color="#B24A4A", label="Generative 5-Sample MC (Lee et al. style)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.0)
    ax1.set_ylabel("Expected Calibration Error (ECE, lower is better)")
    ax1.set_title("(a) Live OpenRouter Probability Calibration (Audit: 0%–6.7% Year Acc.)")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")

    ax2.bar(x - w / 2, s1_dof, width=w, color=C_ALT, label="Single-Pass 7-Bucket (System-One style)")
    ax2.bar(x + w / 2, mc_dof, width=w, color="#B24A4A", label="Generative 5-Sample MC (Lee et al. style)")
    for i, (v1, v2) in enumerate(zip(s1_dof, mc_dof)):
        ax2.text(i + w / 2, v2 + 0.25, f"{v2:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#7A2222")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylabel("Black–Litterman Effective Degrees of Freedom")
    ax2.set_title("(b) Live Posterior Over-Tilting Under Generative MC Dispersion")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGS / "pub_fig05_track2_system1_vs_llm.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    fig01_transmission_waterfall()
    fig02_model_frontier()
    fig03_horizon_and_cost()
    fig04_econ_vs_pca_and_universes()
    fig05_track2_system1_vs_llm()
    print("Generated all 5 publication-v2 figures in results/figures/pub_fig*.png", flush=True)


if __name__ == "__main__":
    main()
