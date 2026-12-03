"""Forecast-level ablations.

Ivan's M6 review: the portfolio-level test is underpowered, so the
forecast-level tests should carry the conclusions.  That raises the bar for
them.  A conclusion resting on one architecture, one value of K and one
universe is not a conclusion, so this script re-runs the forecast comparison
across all three dimensions:

* **architecture** -- LSTM, GRU and a ridge benchmark.  If the target effect
  only appears for one network it is an artefact of that network.
* **number of factors** -- K = 2, 3, 4, 5 on the 30-industry universe.
* **universe size** -- 49 industries with K = 4, which is H2.  At the
  portfolio level H2 is a difference of differences and hopeless; at the
  forecast level it is a straightforward comparison with real power.

Every configuration is scored with the *corrected* inference: Clark-West
clustered by date with a Newey-West correction, and Diebold-Mariano on the
shared target.  The pooled statistic is reported alongside so the size of the
M6 error stays visible.

    python ablations.py --configs all
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (BacktestParams, build_bases, generate_forecasts,
                          quarter_ends, rebalance_dates)
from src.data_loader import DataStore
from src.evaluation import (clark_west, diebold_mariano, forecast_diagnostics,
                            out_of_sample_r2)
from src.factors import count_factors_above_edge
from src.forecaster import TrainConfig

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"
CACHE = ROOT / "results" / "cache"
SAMPLE_START, DESIGN_END = "2000-01-03", "2009-12-31"
EVAL_START, SAMPLE_END = "2010-01-04", "2024-12-31"

for d in (TABLES, CACHE):
    d.mkdir(parents=True, exist_ok=True)


def cache_path(model: str, target: str, universe: int, k: int) -> Path:
    """Where a trained forecast lands.

    Note the asset-target file still carries K in its name, purely so it lines
    up with what ``run_all.py`` writes.  The asset forecast does not actually
    depend on K -- the target is the industry returns either way -- so the
    files for different K are bit-identical and only one of them is ever
    really trained.  Keep that in mind before deleting the cache: retraining
    the K sweep from scratch costs about half an hour of redundant work.
    """
    return CACHE / f"fc_{model}_{target}_u{universe}_k{k}.pkl"


def get(panel, bases, model, target, params, config, rebalances, universe, k):
    """Train-and-forecast with the same on-disk cache run_all.py uses."""
    path = cache_path(model, target, universe, k)
    if path.exists():
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)
    t0 = time.time()
    out = generate_forecasts(panel, bases, model, target, params, config,
                             rebalances, progress=False)
    out["elapsed_s"] = time.time() - t0
    pd.to_pickle(out, path)
    print(f"  {path.name} trained in {out['elapsed_s']/60:.1f} min", flush=True)
    return out


def _basis_for(date: pd.Timestamp, bases: dict) -> object:
    """Active factor basis in force at ``date`` (matching ``src.backtest``)."""
    keys = [d for d in sorted(bases) if d <= date]
    if not keys:
        raise KeyError(f"No factor basis available at {date}")
    return bases[keys[-1]]


def cross_map(asset_fc, factor_fc, bases, columns, k):
    """Cells C and D: each forecaster's output expressed in the other's space,
    using the active quarterly factor basis in force on each forecast date."""
    c = pd.DataFrame(
        {d: _basis_for(d, bases).loadings @ asset_fc.loc[d].to_numpy()
         for d in asset_fc.index},
        index=[f"F{i+1}" for i in range(k)]).T
    d = pd.DataFrame(
        {dt: _basis_for(dt, bases).pseudo_inverse() @ factor_fc.loc[dt].to_numpy()
         for dt in factor_fc.index}, index=columns).T
    return c, d


def score(label, fc, truth):
    """One row of forecast-level evidence."""
    idx = fc.index.intersection(truth.index)
    fc, truth = fc.loc[idx], truth.loc[idx]
    cw = clark_west(fc, truth)
    diag = forecast_diagnostics(fc, truth)
    return {
        "series": label,
        "oos_r2_pct": 100 * out_of_sample_r2(fc, truth),
        "cw_t_clustered": cw["statistic"],
        "cw_p_clustered": cw["p_value"],
        "cw_t_pooled_invalid": cw["statistic_pooled_invalid"],
        "se_inflation": cw["inflation"],
        "ic": diag["ic"],
        "slope": diag["slope"],
        "hit_rate": diag["hit_rate"],
        "n_dates": cw["n_dates"],
    }


def run_config(store, params, config, universe, k, model):
    """Score all four cells for one (universe, K, architecture)."""
    panel = store.panel(universe)
    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
    bases = build_bases(panel, retrain, k, params.factor_window)
    rebalances = rebalance_dates(cal, pd.Timestamp("2009-01-05"),
                                 pd.Timestamp(SAMPLE_END), params.horizon)

    asset = get(panel, bases, model, "asset", params, config, rebalances, universe, k)
    factor = get(panel, bases, model, "factor", params, config, rebalances, universe, k)

    c_fc, d_fc = cross_map(asset["forecast"], factor["forecast"], bases,
                           panel.excess.columns, k)

    tag = f"{model}/u{universe}/K{k}"
    rows = [
        score(f"{tag} A: asset fc on assets", asset["forecast"], asset["realised"]),
        score(f"{tag} D: factor fc on assets", d_fc, asset["realised"]),
        score(f"{tag} C: asset fc on factors", c_fc, factor["realised"]),
        score(f"{tag} B: factor fc on factors", factor["forecast"], factor["realised"]),
    ]

    # The target effect, on each shared target, correctly specified.
    dm = [
        {"config": tag, "comparison": "assets: A vs D",
         **diebold_mariano(asset["forecast"], d_fc, asset["realised"])},
        {"config": tag, "comparison": "factors: C vs B",
         **diebold_mariano(c_fc, factor["forecast"], factor["realised"])},
    ]
    return rows, dm


CONFIGS = [
    # (universe, K, model)
    (30, 3, "lstm"),      # the primary specification, already cached
    (30, 3, "gru"),
    (30, 3, "ridge"),
    (30, 2, "lstm"),
    (30, 4, "lstm"),
    (30, 5, "lstm"),
    (49, 4, "lstm"),      # H2
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="all")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
    params = BacktestParams()
    config = TrainConfig(seeds=tuple(range(args.seeds)))

    wanted = CONFIGS
    if args.configs != "all":
        keys = set(args.configs.split(","))
        wanted = [c for c in CONFIGS if f"{c[2]}-u{c[0]}-k{c[1]}" in keys]

    # Record how many factors clear the edge, for context.
    edges = []
    for n in sorted({c[0] for c in wanted}):
        design = store.panel(n).excess.loc[:DESIGN_END]
        count, eig, edge = count_factors_above_edge(design)
        edges.append({"universe": n, "mp_edge": edge, "n_above_edge": count})
    pd.DataFrame(edges).set_index("universe").to_csv(TABLES / "tab09_edges.csv")

    all_rows, all_dm = [], []
    for universe, k, model in wanted:
        print(f"== {model} u{universe} K{k} ==", flush=True)
        rows, dm = run_config(store, params, config, universe, k, model)
        all_rows += rows
        all_dm += dm
        pd.DataFrame(all_rows).set_index("series").to_csv(
            TABLES / "tab10_ablation_forecast.csv")
        pd.DataFrame(all_dm).set_index("config").to_csv(
            TABLES / "tab11_ablation_dm.csv")

    frame = pd.DataFrame(all_rows).set_index("series")
    pd.set_option("display.width", 250)
    print("\n=== forecast-level ablations ===")
    print(frame[["oos_r2_pct", "cw_t_clustered", "cw_p_clustered",
                 "se_inflation", "ic", "slope"]].round(4).to_string())
    print("\n=== target effect, Diebold-Mariano ===")
    print(pd.DataFrame(all_dm).set_index("config").round(4).to_string())


if __name__ == "__main__":
    main()
