"""Generate all V3 publication figures as vector PDFs with TrueType fonts (pdf.fonttype=42).

Figures produced in ``report_pub/figures_v3/``:
  1. ``fig1_spec_curve.pdf`` : WP6 Simonsohn-Simmons-Nelson specification curve across
     all 38 robustness variants (19 BACKWARD + 19 RETEST), with 95% stationary-bootstrap CIs
     and placebo mean markers.
  2. ``fig2_placebo_distributions.pdf`` : Full circular-shift placebo distributions for
     ΔIR(B−A) and ΔIR(B−A*) on BACKWARD (137 shifts) and RETEST (57 shifts), showing the
     observed values vs. placebo means and 95th percentiles.
  3. ``fig3_transmission_chain.pdf`` : WP8.1 Grinold-Kahn / Clarke-de Silva-Thorley
     fundamental-law transmission chain (Forecast IC -> Posterior IC -> Transfer Coef ->
     Effective Breadth -> Realised Net IR(VA)) for Cells A, B, C, D, A*, A_dof on BACKWARD & RETEST.
  4. ``fig4_crash_and_yearly_va.pdf`` : Yearly value added (bps) and crash-window concentration
     on BACKWARD (1965-1999) and RETEST (2010-2024), highlighting the 2020 COVID rebound
     concentration against historical crash episodes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Mandatory WP10 P2 rule: embed TrueType (Type 42) fonts, never Type 3
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["font.size"] = 8.5
matplotlib.rcParams["axes.titlesize"] = 9.5
matplotlib.rcParams["axes.labelsize"] = 8.5
matplotlib.rcParams["xtick.labelsize"] = 7.5
matplotlib.rcParams["ytick.labelsize"] = 7.5
matplotlib.rcParams["legend.fontsize"] = 7.5

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT / "results" / "v3"
FIG_DIR = ROOT / "report_pub" / "figures_v3"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_spec_curve() -> Path:
    df = pd.read_csv(V3_DIR / "robustness_summary.csv")
    bw_conf = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_conf = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    pretty = {
        "horizon_h5": "Weekly (h=5)",
        "horizon_h21": "Monthly (h=21)",
        "horizon_h63": "Quarterly (h=63, frozen)",
        "cost_0bp": "Cost 0 bp",
        "cost_5bp": "Cost 5 bp",
        "cost_10bp": "Cost 10 bp (primary)",
        "cost_20bp": "Cost 20 bp",
        "cost_30bp": "Cost 30 bp",
        "kappa_0.0": "Hurdle κ = 0",
        "kappa_0.25": "Hurdle κ = 0.25c",
        "kappa_0.5": "Hurdle κ = 0.50c",
        "kappa_1.0": "Hurdle κ = 1.00c",
        "slope_shrink_False": "Slope shrink OFF",
        "slope_shrink_True": "Slope shrink ON",
        "pca_K2": "PCA K = 2",
        "pca_K4": "PCA K = 4",
        "econ_ff5_mom": "FF5 + Momentum",
        "u49_K4": "49 Industries (K=4)",
        "sbm25_K3": "25 Size-BM (K=3)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=False)
    for ax, win, title, pl_mean in (
        (axes[0], "BACKWARD", "BACKWARD (1965–1999, confirmatory)", bw_conf["placebo"]["delta_ir_BA"]["mean"]),
        (axes[1], "RETEST", "RETEST (2010–2024, exploratory re-test)", rt_conf["placebo"]["delta_ir_BA"]["mean"]),
    ):
        sub = df[df["window"] == win].sort_values("delta_ir_BA").reset_index(drop=True)
        y = np.arange(len(sub))
        sig = sub["p_value"] < 0.05
        colors = np.where(sig, "#1f77b4", "#555555")
        ax.axvline(0.0, color="#222222", lw=0.9, ls="-")
        ax.axvline(pl_mean, color="#d62728", lw=1.1, ls="--", label=f"Placebo mean ({pl_mean:+.2f})")

        for i, row in sub.iterrows():
            ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=colors[i], lw=1.1, alpha=0.85)
            ax.scatter(row["delta_ir_BA"], i, color=colors[i], s=26, zorder=3,
                       marker="D" if row["variant"] == "horizon_h63" else "o")

        ax.set_yticks(y)
        ax.set_yticklabels([pretty.get(v, v) for v in sub["variant"]], fontsize=7.2)
        ax.set_xlabel(r"$\Delta\mathrm{IR}(\mathrm{B} - \mathrm{A})$ with 95% stationary-bootstrap CI")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25, ls=":")
        n_pos = int((sub["delta_ir_BA"] > 0).sum())
        n_sig = int(sig.sum())
        ax.text(0.03, 0.96, f"{n_pos}/{len(sub)} positive\n{n_sig}/{len(sub)} with p < 0.05",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
        ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig1_spec_curve.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_placebo_distributions() -> Path:
    bw_pl = pd.read_csv(V3_DIR / "placebo_BACKWARD.csv")
    rt_pl = pd.read_csv(V3_DIR / "placebo_RETEST.csv")
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_c = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9))
    panels = [
        (axes[0], bw_pl["delta_ir_BA"], bw_c["placebo"]["delta_ir_BA"],
         "BACKWARD: H1 ΔIR(B−A)\n(137 circular shifts)"),
        (axes[1], bw_pl["delta_ir_BAstar"], bw_c["placebo"]["delta_ir_BAstar"],
         "BACKWARD: H1-C ΔIR(B−A*)\n(turnover-matched, 137 shifts)"),
        (axes[2], rt_pl["delta_ir_BA"], rt_c["placebo"]["delta_ir_BA"],
         "RETEST: ΔIR(B−A)\n(57 circular shifts)"),
    ]
    for ax, series, summ, title in panels:
        ax.hist(series.dropna(), bins=18, color="#b0c4de", edgecolor="#4a6b8a", alpha=0.85)
        ax.axvline(0.0, color="#666666", lw=0.8, ls=":")
        ax.axvline(summ["mean"], color="#2ca02c", lw=1.3, ls="--", label=f"Mean ({summ['mean']:+.2f})")
        ax.axvline(summ["p95"], color="#ff7f0e", lw=1.3, ls="-.", label=f"95th pct ({summ['p95']:+.2f})")
        ax.axvline(summ["observed"], color="#d62728", lw=1.8, ls="-", label=f"Observed ({summ['observed']:+.2f})")
        ax.set_title(title, fontweight="bold", fontsize=8.5)
        ax.set_xlabel("Information ratio contrast")
        ax.legend(loc="upper left", fontsize=6.6, frameon=True)
        ax.grid(axis="y", alpha=0.25, ls=":")
    axes[0].set_ylabel("Shift count")
    fig.tight_layout()
    out = FIG_DIR / "fig2_placebo_distributions.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_transmission_chain() -> Path:
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_c = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    cells = ["A", "B", "C", "D", "A_star", "A_dof"]
    labels = ["A\n(asset)", "B\n(factor)", "C\n(A→F)", "D\n(F→A)", "A*\n(turn)", "A_dof\n(DoF)"]
    metrics = [
        ("posterior_ic", "Posterior IC\n(30 assets)"),
        ("transfer_coef", "Transfer Coef.\n(TC)"),
        ("breadth_yr", "Effective Breadth\n(BR / yr)"),
        ("realised_net_ir", "Realised Net\nIR(VA)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.8))
    x = np.arange(len(cells))
    w = 0.36
    for ax, (key, title) in zip(axes, metrics):
        vb = [bw_c["fundamental_law"][c][key] for c in cells]
        vr = [rt_c["fundamental_law"][c][key] for c in cells]
        ax.bar(x - w / 2, vb, width=w, color="#1f77b4", label="BACKWARD (1965–99)")
        ax.bar(x + w / 2, vr, width=w, color="#ff7f0e", alpha=0.85, label="RETEST (2010–24)")
        ax.axhline(0.0, color="#333333", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_title(title, fontweight="bold", fontsize=8.3)
        ax.grid(axis="y", alpha=0.25, ls=":")
    axes[0].legend(loc="lower left", fontsize=6.5, frameon=True)
    fig.tight_layout()
    out = FIG_DIR / "fig3_transmission_chain.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_yearly_va_and_crashes() -> Path:
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_c = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 4.6))
    for ax, conf, title in (
        (axes[0], bw_c, "BACKWARD (1965–1999): Annual Value Added (bps) — Cell A vs. Cell B"),
        (axes[1], rt_c, "RETEST (2010–2024): Annual Value Added (bps) — Cell A vs. Cell B"),
    ):
        ya = conf["cells"]["A"]["va_by_year_bps"]
        yb = conf["cells"]["B"]["va_by_year_bps"]
        yrs = sorted(int(k) for k in ya.keys())
        va_a = [ya[str(y)] for y in yrs]
        va_b = [yb[str(y)] for y in yrs]
        x = np.arange(len(yrs))
        w = 0.38
        ax.bar(x - w / 2, va_a, width=w, color="#6c757d", alpha=0.85, label="Cell A (asset views)")
        ax.bar(x + w / 2, va_b, width=w, color="#1f77b4", alpha=0.9, label="Cell B (factor views)")
        ax.axhline(0.0, color="#222222", lw=0.8)
        step = 3 if len(yrs) > 20 else 1
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(yrs[i]) for i in range(0, len(yrs), step)], rotation=0)
        ax.set_ylabel("Annual VA (bps)")
        ax.set_title(title, fontweight="bold", fontsize=8.8)
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.legend(loc="upper left", fontsize=7.2, frameon=True)
    fig.tight_layout()
    out = FIG_DIR / "fig4_crash_and_yearly_va.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    paths = [
        fig1_spec_curve(),
        fig2_placebo_distributions(),
        fig3_transmission_chain(),
        fig4_yearly_va_and_crashes(),
    ]
    for p in paths:
        print(f"Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
