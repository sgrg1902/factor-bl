"""Does the portfolio-level null survive a better forecaster?

The M6 draft concluded that the view structure is not the binding constraint
"at this signal level", with the signal level being the LSTM's.  The
forecast-level ablations then showed the LSTM is the *worst* of the three
forecasters: ridge achieves a positive out-of-sample R-squared on every
target while the LSTM is negative on all of them.

That makes the M6 conclusion conditional in a way that needs testing.  If
better forecasts produce the same null, the conclusion is about the view
structure.  If they do not, the M6 conclusion was really about the LSTM.

This script re-runs the four cells and their neutral-view controls for each
cached forecaster and reports the headline against each one.

    python forecaster_portfolio.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (BacktestParams, build_bases, quarter_ends,
                          rebalance_dates, run_cell)
from src.data_loader import DataStore
from src.evaluation import (annualised, bootstrap_delta_ir, information_ratio,
                            value_added)
from src.views import CELL_SPEC

ROOT = Path(__file__).parent
TABLES = ROOT / "results" / "tables"
CACHE = ROOT / "results" / "cache"
EVAL_START, SAMPLE_END = "2010-01-04", "2024-12-31"


def run_for(model: str, universe: int = 30, k: int = 3):
    store = DataStore(ROOT / "data" / "raw", "2000-01-03", SAMPLE_END)
    panel = store.panel(universe)
    params = BacktestParams()
    cal = panel.excess.index
    bases = build_bases(panel, quarter_ends(cal, pd.Timestamp("2008-12-01"),
                                            pd.Timestamp(SAMPLE_END)),
                        k, params.factor_window)
    rebalance_dates(cal, pd.Timestamp("2009-01-05"), pd.Timestamp(SAMPLE_END),
                    params.horizon)

    asset = pd.read_pickle(CACHE / f"fc_{model}_asset_u{universe}_k{k}.pkl")["forecast"]
    factor = pd.read_pickle(CACHE / f"fc_{model}_factor_u{universe}_k{k}.pkl")["forecast"]
    start, end = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)

    added, stats_rows = {}, []
    for cell in ("A", "B", "C", "D"):
        spec = CELL_SPEC[cell]
        a = asset if spec["target"] == "asset" else None
        f = factor if spec["target"] == "factor" else None
        live = run_cell(cell, panel, bases, a, f, params, start, end)
        ctrl = run_cell(cell, panel, bases, a, f, params, start, end,
                        neutral=True, omega_override=live.omega_path)
        added[cell] = value_added(live.returns_net, ctrl.returns_net)
        s = annualised(live.returns_net)
        stats_rows.append({
            "model": model, "cell": cell,
            "net_sharpe": s["sharpe"],
            "ctrl_sharpe": annualised(ctrl.returns_net)["sharpe"],
            "ir_value_added": information_ratio(added[cell]),
            "turnover": float(live.turnover.mean()),
            "effective_dof": float(live.diagnostics["effective_dof"].mean()),
        })
        print(f"  {model} cell {cell}: IR(VA)={information_ratio(added[cell]):+.3f}",
              flush=True)

    head = []
    for label, (x, y) in {"H1 (B-A)": ("A", "B"),
                          "H3 structure (C-A)": ("A", "C"),
                          "H3 structure (B-D)": ("D", "B"),
                          "H3 target (D-A)": ("A", "D"),
                          "H3 target (B-C)": ("C", "B")}.items():
        head.append({"model": model, "comparison": label,
                     **bootstrap_delta_ir(added[x], added[y])})
    return stats_rows, head


def main():
    all_stats, all_head = [], []
    for model in ("lstm", "gru", "ridge"):
        print(f"== {model} ==", flush=True)
        s, h = run_for(model)
        all_stats += s
        all_head += h

    stats_frame = pd.DataFrame(all_stats).set_index(["model", "cell"])
    head_frame = pd.DataFrame(all_head).set_index(["model", "comparison"])
    stats_frame.to_csv(TABLES / "tab14_portfolio_by_forecaster.csv")
    head_frame.to_csv(TABLES / "tab15_headline_by_forecaster.csv")

    pd.set_option("display.width", 220)
    print("\n=== portfolio statistics by forecaster ===")
    print(stats_frame.round(4).to_string())
    print("\n=== headline by forecaster ===")
    print(head_frame[["delta_ir", "ci_low", "ci_high", "p_value"]].round(4).to_string())


if __name__ == "__main__":
    main()
