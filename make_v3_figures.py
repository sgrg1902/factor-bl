"""Generate all V3 (WP12 JPM) publication figures as vector PDFs with TrueType fonts.

Figures produced in ``report_pub/figures_v3/``:
  1. ``fig1_spec_curve.pdf`` : Simonsohn-Simmons-Nelson specification curve across
     all 38 robustness variants (19 BACKWARD + 19 RETEST).
  2. ``fig2_placebo_distributions.pdf`` : Full circular-shift placebo distributions
     for BACKWARD H1, BACKWARD H1-C, RETEST (asymmetric centring), and RETEST
     (matched centring), with clean non-overlapping x-axis ticks.
  3. ``fig3_transmission_chain.pdf`` : WP12.1 market-timing vs. cross-sectional
     diagnosis — Panel A: per-factor R^2 (F1 market vs. F2 and F3 vs. historical
     mean) and pooled vs. cross-sectional asset IC; Panel B: beta-timing vs.
     beta-neutral VA decomposition (bps/yr) across all cells on BACKWARD.
  4. ``fig4_crash_and_yearly_va.pdf`` : Annual VA (bps) on BACKWARD and RETEST.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Serif"
matplotlib.rcParams["font.size"] = 8.5
matplotlib.rcParams["axes.titlesize"] = 9.0
matplotlib.rcParams["axes.labelsize"] = 8.2
matplotlib.rcParams["xtick.labelsize"] = 7.4
matplotlib.rcParams["ytick.labelsize"] = 7.4
matplotlib.rcParams["legend.fontsize"] = 7.0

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
            is_sig = bool(sig.iloc[i])
            is_base = row["variant"] == "horizon_h63"
            col = "#004c97" if is_sig else "#444444"
            ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=col, lw=1.2 if is_sig else 1.0, alpha=0.9)
            if is_base:
                ax.scatter(row["delta_ir_BA"], i, fc="#b22222", ec="#111111", lw=0.8, s=38, zorder=4, marker="D")
            elif is_sig:
                ax.scatter(row["delta_ir_BA"], i, fc="#004c97", ec="#111111", lw=0.7, s=34, zorder=3, marker="s")
            else:
                ax.scatter(row["delta_ir_BA"], i, fc="white", ec="#333333", lw=1.0, s=28, zorder=3, marker="o")

        ax.set_yticks(y)
        ax.set_yticklabels([pretty.get(v, v) for v in sub["variant"]], fontsize=7.2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(r"$\Delta\mathrm{IR}(\mathrm{B} - \mathrm{A})$ with 95% stationary-bootstrap CI")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25, ls=":")
        n_pos = int((sub["delta_ir_BA"] > 0).sum())
        n_sig = int(sig.sum())
        ax.text(0.03, 0.96, f"{n_pos}/{len(sub)} positive\n{n_sig}/{len(sub)} with p < 0.05",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
        ax.legend(loc="lower right", frameon=True)

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig1_spec_curve.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_placebo_distributions() -> Path:
    bw_pl = pd.read_csv(V3_DIR / "placebo_BACKWARD.csv")
    rt_pl = pd.read_csv(V3_DIR / "placebo_RETEST.csv")
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_c = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.1))
    panels = [
        (axes[0], bw_pl["delta_ir_BA"], bw_c["placebo"]["delta_ir_BA"],
         "BACKWARD: H1 ΔIR(B−A)\n(137 circular shifts)"),
        (axes[1], bw_pl["delta_ir_BAstar"], bw_c["placebo"]["delta_ir_BAstar"],
         "BACKWARD: H1-C ΔIR(B−A*)\n(ex-ante control, 137 shifts)"),
        (axes[2], rt_pl["delta_ir_BA"], rt_c["placebo"]["delta_ir_BA"],
         "RETEST: ΔIR(B−A)\n(asymmetric centring, 57 shifts)"),
    ]
    for ax, series, summ, title in panels:
        ax.hist(series.dropna(), bins=16, color="#c6d4e1", edgecolor="#3b536b", alpha=0.9)
        ax.axvline(0.0, color="#666666", lw=0.8, ls=":")
        ax.axvline(summ["mean"], color="#1b7837", lw=1.4, ls="--", label=f"Mean ({summ['mean']:+.2f})")
        ax.axvline(summ["p95"], color="#d95f02", lw=1.4, ls="-.", label=f"95th pct ({summ['p95']:+.2f})")
        ax.axvline(summ["observed"], color="#b22222", lw=2.0, ls="-", label=f"Observed ({summ['observed']:+.2f})")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_title(title, fontweight="bold", fontsize=8.3)
        ax.set_xlabel("Annualised IR contrast")
        ax.legend(loc="upper left", fontsize=6.4, frameon=True)
        ax.grid(axis="y", alpha=0.25, ls=":")
    axes[0].set_ylabel("Circular-shift count")
    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig2_placebo_distributions.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_transmission_chain() -> Path:
    """WP12.1 diagnosis figure: why market-timing skill does not pay in fully invested portfolios."""
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    wp12 = json.loads((V3_DIR / "wp12_analysis.json").read_text())
    bw12 = wp12["windows"]["BACKWARD"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))

    # Panel A: Per-factor OOS R^2 vs causal historical mean (Ridge on BACKWARD)
    ax = axes[0]
    rf = bw12["forecasts_wp12"]["ridge"]["per_factor"]
    cats = ["Factor 1\n(Market)", "Factor 2\n(Industry rotation)", "Factor 3\n(Industry rotation)"]
    vals_hm = [rf["F1"]["r2_hm_pct"], rf["F2"]["r2_hm_pct"], rf["F3"]["r2_hm_pct"]]
    vals_z = [rf["F1"]["r2_zero_pct"], rf["F2"]["r2_zero_pct"], rf["F3"]["r2_zero_pct"]]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, vals_z, width=w, color="#1f4e79", edgecolor="#111111", lw=0.6, label=r"OOS $R^2$ vs. zero")
    ax.bar(x + w / 2, vals_hm, width=w, color="#d95f02", edgecolor="#111111", lw=0.6, hatch="///", alpha=0.9, label=r"OOS $R^2$ vs. historical mean")
    ax.axhline(0.0, color="#222222", lw=0.8)
    for i, (vz, vh) in enumerate(zip(vals_z, vals_hm)):
        ax.text(i - w / 2, vz + (0.6 if vz >= 0 else -1.5), f"{vz:+.1f}%", ha="center", fontsize=6.8)
        ax.text(i + w / 2, vh + (0.6 if vh >= 0 else -1.5), f"{vh:+.1f}%", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Out-of-sample $R^2$ (%)")
    ax.set_ylim(-20, 12)
    ax.set_title("A. Ridge Factor Skill (BACKWARD 1965–1999)\nAsset pooled IC = +0.157 vs. cross-sectional IC = +0.004", fontweight="bold", fontsize=8.0)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Beta-timing vs. beta-neutral residual VA (bps/yr) across cells on BACKWARD
    ax2 = axes[1]
    cells = ["A", "B", "C", "D", "A_star", "A_dof"]
    clabels = ["A\n(asset)", "B\n(factor)", "C\n(A→F)", "D\n(F→A)", "A*\n(ex-ante)", "A_dof\n(DoF)"]
    bd = bw12["beta_timing_decomposition"]
    beta_va = [bd[c]["beta_timing_bps_yr"] for c in cells]
    res_net = [bd[c]["resid_net_bps_yr"] for c in cells]
    xc = np.arange(len(cells))
    ax2.bar(xc - w / 2, beta_va, width=w, color="#1f4e79", edgecolor="#111111", lw=0.6, label="Market beta-timing VA")
    ax2.bar(xc + w / 2, res_net, width=w, color="#f0a202", edgecolor="#111111", lw=0.6, hatch="///", alpha=0.9, label="Beta-neutral residual VA (net)")
    ax2.axhline(0.0, color="#222222", lw=0.8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=7.0)
    ax2.set_ylabel("Annualised Value Added (bps/yr)")
    ax2.set_title("B. VA Decomposition (BACKWARD 1965–1999)\nFully invested portfolios convert F1 skill via beta tilts only", fontweight="bold", fontsize=8.0)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True)
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig3_transmission_chain.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_yearly_va_and_crashes() -> Path:
    bw_c = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())
    rt_c = json.loads((V3_DIR / "confirm_RETEST.json").read_text())

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 4.5))
    for ax, conf, title in (
        (axes[0], bw_c, "BACKWARD (1965–1999): Annual Value Added (bps), Cell A vs. Cell B"),
        (axes[1], rt_c, "RETEST (2010–2024): Annual Value Added (bps), Cell A vs. Cell B"),
    ):
        ya = conf["cells"]["A"]["va_by_year_bps"]
        yb = conf["cells"]["B"]["va_by_year_bps"]
        yrs = sorted(int(k) for k in ya.keys())
        va_a = [ya[str(y)] for y in yrs]
        va_b = [yb[str(y)] for y in yrs]
        x = np.arange(len(yrs))
        w = 0.38
        ax.bar(x - w / 2, va_a, width=w, color="#ced4da", edgecolor="#333333", lw=0.5, hatch="///", label="Cell A (asset views)")
        ax.bar(x + w / 2, va_b, width=w, color="#1f4e79", edgecolor="#111111", lw=0.5, label="Cell B (factor views)")
        ax.axhline(0.0, color="#222222", lw=0.8)
        step = 3 if len(yrs) > 20 else 1
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(yrs[i]) for i in range(0, len(yrs), step)], rotation=0)
        ax.set_ylabel("Annual VA (bps)")
        ax.set_title(title, fontweight="bold", fontsize=8.6)
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.legend(loc="upper left", fontsize=7.2, frameon=True)
    fig.tight_layout()
    out = FIG_DIR / "fig4_crash_and_yearly_va.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    for p in (fig1_spec_curve(), fig2_placebo_distributions(),
              fig3_transmission_chain(), fig4_yearly_va_and_crashes()):
        print(f"Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
