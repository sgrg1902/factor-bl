"""Publication figures for the final report.

Each figure has one job, and the job picks the form:

1. eigenvalue spectrum    -- magnitude against a threshold: why K is determined
2. cumulative value added -- change over time: the core result
3. placebo distribution   -- distribution with a reference: is it unusual?
4. Clark-West correction  -- paired before/after: the M6 inference error
5. target effect          -- slope chart: consistency of direction
6. mechanism              -- two measures, two scales, so two panels
7. headline by forecaster -- effect size with intervals against zero

Palette is the validated categorical default, slots 1-4, which clears the
lightness band, chroma floor, adjacent-pair CVD separation and normal-vision
floor.  Two slots sit under 3:1 contrast on a light surface, so every figure
carries visible labels or a legend and never relies on colour alone.

    python make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
TABLES = ROOT / "results" / "tables"
CACHE = ROOT / "results" / "cache"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#b8b7b2", "#e8e7e3"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8,
    "grid.color": GRID, "grid.linewidth": 0.7,
})


def tidy(ax, axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(axis == "y")
    ax.xaxis.grid(axis == "x")


def save(fig, name):
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.name}")


# ----------------------------------------------------------------- figure 1
def fig_eigenvalues():
    frame = pd.read_csv(TABLES / "tab01_factor_count.csv")
    row = frame[frame["universe"].str.startswith("30")].iloc[0]
    eig = [float(row[f"eig{i}"]) for i in range(1, 7)]
    edge = float(row["mp_edge"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    x = np.arange(1, 7)
    colours = [BLUE if e > edge else MUTED for e in eig]

    ax1.bar(x, eig, color=colours, width=0.62)
    ax1.axhline(edge, color=ORANGE, lw=1.8, zorder=3)
    ax1.annotate(f"noise edge {edge:.2f}", (6.5, edge), xytext=(0, 5),
                 textcoords="offset points", ha="right", color=ORANGE,
                 fontsize=7.5, fontweight="bold")
    ax1.annotate(f"{eig[0]:.1f}", (1, eig[0]), xytext=(0, 3),
                 textcoords="offset points", ha="center", fontsize=7.5,
                 color=INK2)
    ax1.set_title("a. Full spectrum")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Correlation eigenvalue")
    ax1.set_xticks(x)
    tidy(ax1)

    ax2.bar(x[1:], eig[1:], color=colours[1:], width=0.62)
    ax2.axhline(edge, color=ORANGE, lw=1.8, zorder=3)
    ax2.annotate(f"Marchenko-Pastur edge = {edge:.2f}", (6.5, edge),
                 xytext=(0, 5), textcoords="offset points", ha="right",
                 color=ORANGE, fontsize=8, fontweight="bold")
    for xi, e in zip(x[1:], eig[1:]):
        ax2.annotate(f"{e:.2f}", (xi, e), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=7.5,
                     color=INK2)
    ax2.set_title("b. Components 2-6, zoomed")
    ax2.set_xlabel("Principal component")
    ax2.set_ylabel("Correlation eigenvalue")
    ax2.set_xticks(x[1:])
    ax2.set_ylim(0, max(eig[1:]) * 1.45)
    tidy(ax2)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=MUTED)]
    ax2.legend(handles, ["Above the edge: retained as a factor",
                         "Inside the noise band: discarded"],
               loc="upper right")
    fig.suptitle("Three components clear the noise edge, so K = 3 is "
                 "determined by the data rather than chosen",
                 x=0.005, ha="left", fontsize=10, fontweight="bold",
                 color=INK, y=1.05)
    fig.text(0.005, -0.10,
             "Correlation-matrix eigenvalues, 30 Fama-French industry "
             "portfolios, daily returns over the 2000-2009 design sample "
             "(T = 2,515, N = 30).\nThe edge is (1 + sqrt(N/T))^2, the largest "
             "eigenvalue expected from pure noise.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig01_eigenvalues")


# ----------------------------------------------------------------- figure 2
def fig_value_added(compact=False):
    """The core result.  ``compact`` drops the footnote and shortens the
    canvas, for the one-page Solution Design Document where the surrounding
    prose already supplies the method."""
    added = pd.read_pickle(CACHE / "cells_primary.pkl")["added"]

    fig, ax = plt.subplots(figsize=(7.4, 2.5 if compact else 3.2))
    for cell, colour, label, dy in (
            ("A", BLUE, "Cell A - views on 30 industries", 9),
            ("B", ORANGE, "Cell B - views on 3 factors", -9)):
        series = pd.Series(added[cell]).dropna()
        curve = ((1.0 + series).cumprod() - 1.0) * 100
        ax.plot(curve.index, curve.values, color=colour, lw=2, label=label)
        ax.annotate(f"{cell}: {curve.iloc[-1]:.0f}%",
                    (curve.index[-1], curve.iloc[-1]),
                    xytext=(7, dy), textcoords="offset points", color=colour,
                    fontsize=8.5, fontweight="bold", va="center")

    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("Cumulative value added over the\nneutral-view control (%)")
    ax.set_xlabel("Year")
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(loc="lower left")
    tidy(ax)
    ax.set_title("Both view structures destroy value against their own "
                 "control, throughout the evaluation sample", pad=9,
                 fontsize=10)
    if compact:
        save(fig, "fig02_value_added_compact")
        return
    fig.text(0.005, -0.12,
             "Value added is each cell's net return less that of its "
             "neutral-view control, which shares the same P, Omega, tau, "
             "optimiser and transaction costs but carries views\nwith no "
             "information. LSTM forecasts, 753 weekly rebalances from January "
             "2010 to December 2024, net of 10 basis points per side.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig02_value_added")


# ----------------------------------------------------------------- figure 3
def fig_placebo():
    draws = pd.read_csv(TABLES / "tab05_placebo_draws.csv")["delta_ir"].to_numpy()
    head = pd.read_csv(TABLES / "tab04_headline.csv")
    actual = float(head.loc[0, "delta_ir"])
    p95 = float(np.percentile(draws, 95))
    pct = 100.0 * float((draws < actual).mean())

    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.hist(draws, bins=26, color=BLUE, alpha=0.8, edgecolor=SURFACE, lw=1.2)
    ax.axvline(p95, color=MUTED, lw=1.6, ls="--")
    ax.axvline(actual, color=ORANGE, lw=2.2)

    counts = ax.get_ylim()[1]
    ax.set_ylim(0, counts * 1.42)                      # headroom for labels
    ax.annotate(f"95th percentile of\nplacebo draws = {p95:+.2f}",
                (p95, counts * 1.06), xytext=(7, 0),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=8, color=INK2)
    ax.annotate(f"observed = {actual:+.3f}\n{pct:.0f}th percentile of placebo",
                (actual, counts * 1.06), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color=ORANGE, fontweight="bold")

    ax.set_xlabel("Delta IR between cell B and cell A "
                  "(annualised information-ratio units)")
    ax.set_ylabel("Number of placebo draws")
    tidy(ax)
    ax.set_title("The observed headline sits inside the placebo distribution, "
                 "not beyond it", pad=9, fontsize=10)
    fig.text(0.005, -0.14,
             "200 time-shifted draws. Each replaces the view surprise Q - P*Pi "
             "at week t with the surprise from week t - s, keeping the current "
             "prior and the live cell's Omega path,\nwhich destroys forecast "
             "timing while preserving view dispersion and cross-sectional "
             "shape. The pre-registered rule requires the observed value to "
             "exceed the 95th percentile.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig03_placebo")


# ----------------------------------------------------------------- figure 4
def fig_clark_west():
    frame = pd.read_csv(TABLES / "tab08_clustered_clarkwest.csv")
    labels = [s.split(":")[0] for s in frame["series"]]
    detail = [s.split(": ")[1] for s in frame["series"]]
    pooled = frame["t_pooled_iid"].to_numpy()
    clustered = frame["t_clustered_nw"].to_numpy()
    y = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    for yi, p, c in zip(y, pooled, clustered):
        ax.annotate("", xy=(c, yi), xytext=(p, yi),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5,
                                    shrinkA=5, shrinkB=5))
    ax.scatter(pooled, y, s=66, color=ORANGE, zorder=3, edgecolor=SURFACE,
               linewidth=1.5, label="Pooled as independent (M6 draft, invalid)")
    ax.scatter(clustered, y, s=66, color=BLUE, zorder=4, edgecolor=SURFACE,
               linewidth=1.5,
               label="Clustered by date, Newey-West (corrected)")

    ax.axvline(1.645, color=INK2, lw=1, ls=":")
    ax.annotate("one-sided 5%\ncritical value, 1.645", (1.645, y.min() - 0.52),
                xytext=(-6, 0), textcoords="offset points", fontsize=7.5,
                color=INK2, va="center", ha="right")
    for yi, p, c in zip(y, pooled, clustered):
        ax.annotate(f"{c:.2f}", (c, yi), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.5,
                    color=BLUE, fontweight="bold")
        if abs(p - c) > 0.25:
            ax.annotate(f"{p:.2f}", (p, yi), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=7.5,
                        color=ORANGE, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"Cell {l}\n{d}" for l, d in zip(labels, detail)],
                       fontsize=7.5)
    ax.set_xlabel("Clark-West t-statistic against the nested zero forecast")
    ax.set_xlim(0, float(pooled.max()) * 1.18)
    ax.set_ylim(y.min() - 0.7, y.max() + 1.1)
    ax.legend(loc="lower right")
    tidy(ax, axis="x")
    ax.set_title("Pooling correlated industry-date pairs inflated the "
                 "Clark-West statistic three- to fourfold", pad=9, fontsize=10)
    fig.text(0.005, -0.15,
             "The Clark-West term has an average pairwise cross-sectional "
             "correlation of 0.595 across the thirty industries, so pooling "
             "24,120 industry-date pairs treats dependent\nobservations as "
             "independent. Cells C and B are scored on factor portfolios, "
             "which are mutually orthogonal by construction, so their "
             "statistics barely move (1.01x and 1.03x).",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig04_clark_west")


# ----------------------------------------------------------------- figure 5
def fig_target_effect():
    frame = pd.read_csv(TABLES / "tab13_target_effect_across_configs.csv",
                        index_col=0)
    order = ["lstm/u30/K2", "lstm/u30/K3", "lstm/u30/K4", "lstm/u30/K5",
             "gru/u30/K3", "ridge/u30/K3", "lstm/u49/K4"]
    pretty = {"lstm/u30/K2": "LSTM\nK = 2", "lstm/u30/K3": "LSTM\nK = 3",
              "lstm/u30/K4": "LSTM\nK = 4", "lstm/u30/K5": "LSTM\nK = 5",
              "gru/u30/K3": "GRU\nK = 3", "ridge/u30/K3": "Ridge\nK = 3",
              "lstm/u49/K4": "LSTM, 49 ind.\nK = 4"}
    frame = frame.loc[[c for c in order if c in frame.index]]

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    x = np.arange(len(frame))
    for xi, (a, d) in enumerate(zip(frame["R2 A"], frame["R2 D"])):
        ax.annotate("", xy=(xi, d), xytext=(xi, a),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5,
                                    shrinkA=4, shrinkB=4))
    ax.scatter(x, frame["R2 A"], s=70, color=BLUE, zorder=3,
               edgecolor=SURFACE, linewidth=1.5,
               label="A - forecaster trained on individual industries")
    ax.scatter(x, frame["R2 D"], s=70, color=ORANGE, zorder=4,
               edgecolor=SURFACE, linewidth=1.5,
               label="D - forecaster trained on factor portfolios")
    ax.axhline(0, color=INK2, lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels([pretty[c] for c in frame.index], fontsize=7.5)
    ax.set_xlim(-0.6, len(frame) - 0.4)
    lo = float(min(frame["R2 A"].min(), frame["R2 D"].min()))
    hi = float(max(frame["R2 A"].max(), frame["R2 D"].max()))
    ax.set_ylim(lo - 0.08, hi + 0.42)
    ax.set_ylabel("Out-of-sample R-squared on the\nshared industry target (%)")
    ax.legend(loc="upper left")
    tidy(ax)
    ax.set_title("The factor-trained forecaster beats the asset-trained one "
                 "on the same target in all seven configurations",
                 pad=9, fontsize=10)
    fig.text(0.005, -0.19,
             "Both forecasters are scored on identical industry returns, so "
             "the comparison isolates the training target and nothing else. "
             "Arrows run from A to D. The direction is\nthe same in 7 of 7 "
             "configurations on R-squared, on the information coefficient and "
             "on the attenuation slope. The individual Diebold-Mariano tests "
             "remain insignificant in\n6 of 7, and the seven configurations "
             "share data and overlapping models, so this is reported as "
             "consistency of direction rather than as a p-value.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig05_target_effect")


# ----------------------------------------------------------------- figure 6
def fig_mechanism():
    frame = pd.read_csv(TABLES / "tab03_portfolio.csv", index_col=0)
    cells = list(frame.index)
    asset_view = {"A", "D"}          # P = I: views on individual industries
    colours = [BLUE if c in asset_view else ORANGE for c in cells]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    x = np.arange(len(cells))

    for ax, col, title, ylab in (
            (ax1, "effective_dof", "a. Degrees of freedom the views control",
             "tr[(A+B)^-1 B], out of 30 assets"),
            (ax2, "turnover", "b. Portfolio turnover per rebalance",
             "Sum of absolute weight changes")):
        vals = frame[col].to_numpy()
        ax.bar(x, vals, color=colours, width=0.6)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=INK2)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Cell {c}" for c in cells])
        ax.set_ylim(0, float(vals.max()) * 1.26)
        tidy(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(handles, ["Views on individual industries (P = I)",
                         "Views on factor portfolios"],
               loc="upper left", bbox_to_anchor=(0.005, 1.07), ncol=2)
    fig.suptitle("The structure behaves as the theory predicts: factor views "
                 "control five times fewer degrees of freedom and trade less",
                 x=0.005, ha="left", fontsize=10, fontweight="bold",
                 color=INK, y=1.14)
    fig.text(0.005, -0.10,
             "Averages over 753 weekly rebalances, LSTM forecasts. The "
             "effective degrees of freedom measure how much of the "
             "thirty-dimensional posterior the views actually move.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig06_mechanism")


# ----------------------------------------------------------------- figure 7
def fig_headline_by_forecaster():
    frame = pd.read_csv(TABLES / "tab15_headline_by_forecaster.csv")
    frame = frame[frame["comparison"] == "H1 (B-A)"].reset_index(drop=True)
    pretty = {"lstm": "LSTM", "gru": "GRU", "ridge": "Ridge"}
    quality = {"lstm": "out-of-sample R-sq.  -0.64 to -0.52",
               "gru": "out-of-sample R-sq.  -0.25 to +0.15",
               "ridge": "out-of-sample R-sq.  +0.54 to +0.91"}

    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    y = np.arange(len(frame))[::-1]
    for yi, (_, row) in zip(y, frame.iterrows()):
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=BLUE, lw=3.5,
                solid_capstyle="round", alpha=0.4, zorder=2)
        ax.scatter([row["delta_ir"]], [yi], s=78, color=BLUE, zorder=3)
        ax.annotate(f"{row['delta_ir']:+.3f}   p = {row['p_value']:.2f}",
                    (row["ci_high"], yi), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK2)
    ax.axvline(0, color=ORANGE, lw=1.8, zorder=1)
    ax.annotate("no difference", (0, y.max() + 0.52), xytext=(5, 0),
                textcoords="offset points", fontsize=7.5, color=ORANGE,
                fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{pretty[m]}\n{quality[m]}" for m in frame["model"]],
                       fontsize=8)
    ax.set_xlabel("Delta IR between cell B and cell A, with 95% bootstrap "
                  "confidence interval")
    ax.set_xlim(-0.55, 1.05)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.95)
    tidy(ax, axis="x")
    ax.set_title("The null holds for every forecaster, including the one with "
                 "positive out-of-sample skill", pad=9, fontsize=10)
    fig.text(0.005, -0.17,
             "Paired stationary bootstrap, 5,000 resamples, identical index "
             "path for both series. Every interval contains zero. Ridge is the "
             "strongest forecaster in the study - a clustered\nClark-West p of "
             "0.004 and a positive R-squared on all four targets - yet it "
             "produces the most negative Delta IR of the three, so the null is "
             "not an artefact of a weak forecaster.",
             fontsize=7.5, color=INK2, ha="left")
    save(fig, "fig07_headline_by_forecaster")


def main():
    print(f"figures -> {FIGS}")
    for fn in (fig_eigenvalues, fig_value_added, fig_placebo, fig_clark_west,
               fig_target_effect, fig_mechanism, fig_headline_by_forecaster,
               lambda: fig_value_added(compact=True)):
        try:
            fn()
        except Exception as exc:                                 # noqa: BLE001
            print(f"  FAILED {fn.__name__}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
