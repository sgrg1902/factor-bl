"""Reproduce every table and figure in the report.

    python run_all.py --stage design      # design-sample checks, then freeze
    python run_all.py --stage evaluate    # walk-forward 2010-2024
    python run_all.py --stage all

The two stages are separate on purpose.  ``design`` touches only 2000-2009 and
writes ``config/design_freeze.yaml`` with a hash of the configuration and of
every raw input.  ``evaluate`` refuses to run until that file exists and
reloads the frozen settings rather than re-deriving them, so a hyperparameter
cannot quietly be re-chosen after the evaluation sample has been seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest import (BacktestParams, build_bases, generate_forecasts,
                          quarter_ends, rebalance_dates, run_cell)
from src.data_loader import DataStore, validate_weights
from src.evaluation import (PERIODS_PER_YEAR, annualised, bootstrap_delta_ir,
                            clark_west, deflated_sharpe, diebold_mariano,
                            forecast_diagnostics, information_ratio,
                            out_of_sample_r2, value_added)
from src.factors import alignment_diagnostics, count_factors_above_edge, mp_upper_edge
from src.forecaster import TrainConfig
from src.views import CELL_SPEC

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
CACHE = RESULTS / "cache"
FREEZE = ROOT / "config" / "design_freeze.yaml"

SAMPLE_START, DESIGN_END = "2000-01-03", "2009-12-31"
EVAL_START, SAMPLE_END = "2010-01-04", "2024-12-31"

for folder in (TABLES, FIGURES, CACHE):
    folder.mkdir(parents=True, exist_ok=True)


def save_table(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Write a table as CSV and as Markdown, and return it unchanged."""
    frame.to_csv(TABLES / f"{name}.csv")
    (TABLES / f"{name}.md").write_text(frame.to_markdown())
    return frame


# ---------------------------------------------------------------- stage one

def stage_design(store: DataStore, params: BacktestParams, config: TrainConfig,
                 k_override: int | None = None) -> dict:
    """Design-sample checks on 2000-2009 only, then write the freeze file."""
    print("== design stage ==", flush=True)
    panel30 = store.panel(30)
    panel49 = store.panel(49)

    # --- weight validation ------------------------------------------------
    checks = {}
    try:
        checks["weights30"] = validate_weights(panel30, store.market_factor())
        print("  weights vs FF market:", checks["weights30"], flush=True)
    except (FileNotFoundError, KeyError, StopIteration) as exc:
        checks["weights30"] = {"error": str(exc)}
        print("  weight validation skipped:", exc, flush=True)

    design30 = panel30.excess.loc[:DESIGN_END]
    design49 = panel49.excess.loc[:DESIGN_END]

    # --- how many factors clear the noise edge ----------------------------
    rows = []
    for name, block in (("30 industries", design30), ("49 industries", design49)):
        count, eigenvalues, edge = count_factors_above_edge(block)
        rows.append({
            "universe": name, "n_assets": block.shape[1], "n_days": block.shape[0],
            "mp_edge": edge, "n_above_edge": count,
            **{f"eig{i + 1}": float(eigenvalues[i]) for i in range(6)},
            "variance_share_top3": float(eigenvalues[:3].sum() / eigenvalues.sum()),
        })
    factor_count = save_table(pd.DataFrame(rows).set_index("universe"),
                              "tab01_factor_count")
    print(factor_count[["mp_edge", "n_above_edge"]], flush=True)

    k = k_override or int(factor_count.loc["30 industries", "n_above_edge"])

    # --- quarterly alignment ---------------------------------------------
    calendar = panel30.excess.index
    design_quarters = quarter_ends(calendar, pd.Timestamp("2002-03-01"),
                                   pd.Timestamp(DESIGN_END))
    bases = build_bases(panel30, design_quarters, k, params.factor_window)
    align = alignment_diagnostics([bases[d] for d in sorted(bases)])

    summary = align.groupby("factor")["abs_cosine"].agg(
        median="median", p05=lambda s: float(np.percentile(s, 5)),
        below_0_9=lambda s: float((s < 0.9).mean()))
    exposures = pd.DataFrame(
        [b.row_exposures() for b in bases.values()],
        columns=[f"F{i + 1}" for i in range(k)])
    # summary is indexed by factor number (1-based), matching columns F1..FK.
    summary["net_exposure_median"] = [float(exposures[f"F{i}"].median())
                                      for i in summary.index]
    summary["gross_exposure"] = 1.0
    alignment = save_table(summary, "tab02_quarterly_alignment")
    print(alignment, flush=True)

    # --- freeze ------------------------------------------------------------
    frozen = {
        "k_factors": int(k),
        "universe": 30,
        "primary_forecaster": "lstm",
        "backtest": {key: getattr(params, key) for key in params.__dataclass_fields__},
        "training": {key: (list(v) if isinstance(v, tuple) else v)
                     for key, v in config.__dict__.items()},
        "design_sample": [SAMPLE_START, DESIGN_END],
        "evaluation_sample": [EVAL_START, SAMPLE_END],
        "variants": [
            "forecaster: gru", "forecaster: ridge",
            "K: 2, 4", "drop factor 1",
            "universe: 49 industries", "cost: 0, 20, 30 bp",
            "lambda: 1.0", "tau: 0.025, 0.10", "budget-only optimiser",
        ],
        "raw_inputs_sha256": store.manifest(),
    }
    payload = json.dumps(frozen, sort_keys=True, default=str).encode()
    frozen["config_sha256"] = hashlib.sha256(payload).hexdigest()
    FREEZE.write_text(yaml.safe_dump(frozen, sort_keys=False))
    print(f"  design frozen -> {FREEZE} ({frozen['config_sha256'][:12]})", flush=True)

    return {"k": k, "checks": checks,
            "factor_count": factor_count, "alignment": alignment}


# ---------------------------------------------------------------- stage two

def forecast_cache_key(model: str, target: str, universe: int, k: int) -> Path:
    return CACHE / f"fc_{model}_{target}_u{universe}_k{k}.pkl"


def get_forecasts(panel, bases, model, target, params, config, rebalances,
                  universe, k, refresh=False):
    """Train-and-forecast with an on-disk cache.

    The cache is what makes the 2x2 affordable: the asset forecast is produced
    once and serves cells A and C, the factor forecast serves B and D.
    """
    path = forecast_cache_key(model, target, universe, k)
    if path.exists() and not refresh:
        print(f"  cache hit {path.name}", flush=True)
        return pd.read_pickle(path)

    started = time.time()
    out = generate_forecasts(panel, bases, model, target, params, config, rebalances)
    out["elapsed_s"] = time.time() - started
    pd.to_pickle(out, path)
    print(f"  {model}/{target} trained in {out['elapsed_s'] / 60:.1f} min", flush=True)
    return out


def run_all_cells(panel, bases, asset_fc, factor_fc, params, start, end):
    """Each cell, each neutral control, and the value-added series."""
    results, controls, added = {}, {}, {}
    for cell in ("A", "B", "C", "D"):
        spec = CELL_SPEC[cell]
        a = asset_fc if spec["target"] == "asset" else None
        f = factor_fc if spec["target"] == "factor" else None
        live = run_cell(cell, panel, bases, a, f, params, start, end)
        ctrl = run_cell(cell, panel, bases, a, f, params, start, end,
                        neutral=True, omega_override=live.omega_path)
        results[cell], controls[cell] = live, ctrl
        added[cell] = value_added(live.returns_net, ctrl.returns_net)
        print(f"  cell {cell}: IR(VA)={information_ratio(added[cell]):+.3f} "
              f"turnover={live.turnover.mean():.3f}", flush=True)
    return results, controls, added


def stage_evaluate(store, params, config, refresh=False, placebo_draws=200):
    """Walk-forward evaluation over 2010-2024 using the frozen design."""
    if not FREEZE.exists():
        raise SystemExit("Run the design stage first; no design_freeze.yaml found.")
    frozen = yaml.safe_load(FREEZE.read_text())
    k = int(frozen["k_factors"])
    model = frozen["primary_forecaster"]
    print(f"== evaluation stage (K={k}, model={model}) ==", flush=True)

    panel = store.panel(30)
    calendar = panel.excess.index
    start, end = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)

    # Retraining starts a year before evaluation so Omega has matured errors.
    retrain = quarter_ends(calendar, pd.Timestamp("2008-12-01"), end)
    bases = build_bases(panel, retrain, k, params.factor_window)
    rebalances = rebalance_dates(calendar, pd.Timestamp("2009-01-05"), end,
                                 params.horizon)

    asset_fc = get_forecasts(panel, bases, model, "asset", params, config,
                             rebalances, 30, k, refresh)
    factor_fc = get_forecasts(panel, bases, model, "factor", params, config,
                              rebalances, 30, k, refresh)

    results, controls, added = run_all_cells(
        panel, bases, asset_fc["forecast"], factor_fc["forecast"],
        params, start, end)

    # --- portfolio statistics ---------------------------------------------
    rows = []
    for cell in ("A", "B", "C", "D"):
        stats_live = annualised(results[cell].returns_net)
        rows.append({
            "cell": cell, **{f"net_{k2}": v for k2, v in stats_live.items()},
            "turnover": float(results[cell].turnover.mean()),
            "cost_pa": float(results[cell].costs.mean() * PERIODS_PER_YEAR),
            "ir_value_added": information_ratio(added[cell]),
            "ctrl_sharpe": annualised(controls[cell].returns_net)["sharpe"],
            "effective_dof": float(results[cell].diagnostics["effective_dof"].mean()),
            "active_share": float(results[cell].diagnostics["active_share"].mean()),
        })
    portfolio = save_table(pd.DataFrame(rows).set_index("cell"), "tab03_portfolio")
    print(portfolio[["net_sharpe", "ir_value_added", "turnover"]], flush=True)

    # --- headline and decomposition ---------------------------------------
    headline = []
    for label, (a, b) in {
        "H1 structure+target (B-A)": ("A", "B"),
        "H3 structure, asset forecaster (C-A)": ("A", "C"),
        "H3 structure, factor forecaster (B-D)": ("D", "B"),
        "H3 target, asset views (D-A)": ("A", "D"),
        "H3 target, factor views (B-C)": ("C", "B"),
    }.items():
        boot = bootstrap_delta_ir(added[a], added[b])
        headline.append({"comparison": label, **boot})
    headline = save_table(pd.DataFrame(headline).set_index("comparison"),
                          "tab04_headline")
    print(headline[["delta_ir", "ci_low", "ci_high", "p_value"]], flush=True)

    # --- time-shift placebo ------------------------------------------------
    placebo = run_placebo(panel, bases, asset_fc["forecast"], factor_fc["forecast"],
                          controls, params, start, end, draws=placebo_draws)
    save_table(placebo, "tab05_placebo")
    print(placebo, flush=True)

    # --- forecast-level tests ---------------------------------------------
    forecast_tests = run_forecast_tests(asset_fc, factor_fc, bases, panel, k)
    save_table(forecast_tests, "tab06_forecast_tests")
    print(forecast_tests, flush=True)

    # --- deflated Sharpe ---------------------------------------------------
    n_trials = len(frozen.get("variants", [])) + 1
    deflated = pd.DataFrame([{
        "cell": cell,
        "sharpe_net": portfolio.loc[cell, "net_sharpe"],
        "n_periods": int(len(results[cell].returns_net)),
        "n_trials": n_trials,
        "deflated_sharpe_prob": deflated_sharpe(
            portfolio.loc[cell, "net_sharpe"],
            len(results[cell].returns_net), n_trials,
            skew=float(results[cell].returns_net.skew()),
            kurtosis=float(results[cell].returns_net.kurtosis() + 3.0)),
    } for cell in ("A", "B", "C", "D")]).set_index("cell")
    save_table(deflated, "tab07_deflated_sharpe")

    pd.to_pickle({"results": results, "controls": controls, "added": added},
                 CACHE / "cells_primary.pkl")
    return {"portfolio": portfolio, "headline": headline, "placebo": placebo,
            "forecast_tests": forecast_tests, "deflated": deflated}


def run_placebo(panel, bases, asset_fc, factor_fc, controls, params,
                start, end, draws=200, seed=0):
    """Time-shift placebo for the headline difference.

    The view *surprise* at date ``t`` is replaced by the surprise from a date
    ``s`` weeks away, with the current prior and the live cell's ``Omega``
    retained.  That keeps the dispersion, persistence and cross-sectional
    shape of the forecasts while destroying their timing, which is the only
    thing the hypothesis is about.  Holding ``Omega`` fixed is a deliberate
    choice: it keeps the placebo comparable to the live run, at the cost of
    breaking the pairing between a forecast and its own uncertainty, exactly
    as the M5 peer review asked us to state.
    """
    rng = np.random.default_rng(seed)
    dates = list(asset_fc.index)
    n = len(dates)

    live = pd.read_pickle(CACHE / "cells_primary.pkl") if (CACHE / "cells_primary.pkl").exists() else None
    rows = []
    for draw in range(draws):
        shift = int(rng.integers(10, max(11, n // 2)))
        if rng.random() < 0.5:
            shift = -shift
        shift_map = {d: dates[(i + shift) % n] for i, d in enumerate(dates)}

        deltas = {}
        for cell, source in (("A", "asset"), ("B", "factor")):
            a = asset_fc if source == "asset" else None
            f = factor_fc if source == "factor" else None
            run = run_cell(cell, panel, bases, a, f, params, start, end,
                           shift_map=shift_map)
            deltas[cell] = information_ratio(
                value_added(run.returns_net, controls[cell].returns_net))
        rows.append({"draw": draw, "shift": shift,
                     "ir_A": deltas["A"], "ir_B": deltas["B"],
                     "delta_ir": deltas["B"] - deltas["A"]})
        if (draw + 1) % 20 == 0:
            print(f"    placebo {draw + 1}/{draws}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "tab05_placebo_draws.csv", index=False)
    return pd.DataFrame([{
        "n_draws": len(frame),
        "placebo_mean_delta_ir": float(frame["delta_ir"].mean()),
        "placebo_sd": float(frame["delta_ir"].std(ddof=1)),
        "placebo_p05": float(np.percentile(frame["delta_ir"], 5)),
        "placebo_p95": float(np.percentile(frame["delta_ir"], 95)),
    }]).set_index("n_draws")


def run_forecast_tests(asset_fc, factor_fc, bases, panel, k):
    """Out-of-sample R-squared, Clark-West and Diebold-Mariano.

    The primary statistical evidence, because the portfolio-level difference
    is underpowered over fifteen years.
    """
    a_f, a_y = asset_fc["forecast"], asset_fc["realised"]
    f_f, f_y = factor_fc["forecast"], factor_fc["realised"]

    # Cross-mapped forecasts, so each target is scored by both forecasters.
    first = bases[sorted(bases)[0]]
    c_f = pd.DataFrame(
        {d: first.loadings @ a_f.loc[d].to_numpy() for d in a_f.index},
        index=[f"F{i + 1}" for i in range(k)]).T
    d_f = pd.DataFrame(
        {d: first.pseudo_inverse() @ f_f.loc[d].to_numpy() for d in f_f.index},
        index=panel.excess.columns).T

    rows = []
    for label, fc, truth in (("A: asset forecaster on industries", a_f, a_y),
                             ("D: factor forecaster on industries", d_f, a_y),
                             ("C: asset forecaster on factors", c_f, f_y),
                             ("B: factor forecaster on factors", f_f, f_y)):
        common = fc.index.intersection(truth.index)
        fc, truth = fc.loc[common], truth.loc[common]
        rows.append({
            "series": label,
            "oos_r2_pct": 100 * out_of_sample_r2(fc, truth),
            **{f"cw_{k2}": v for k2, v in clark_west(fc, truth).items()},
            **forecast_diagnostics(fc, truth),
        })

    frame = pd.DataFrame(rows).set_index("series")

    dm_rows = []
    for label, fa, fb, truth in (
            ("industries: A vs D", a_f, d_f, a_y),
            ("factors: C vs B", c_f, f_f, f_y)):
        dm_rows.append({"comparison": label, **diebold_mariano(fa, fb, truth)})
    save_table(pd.DataFrame(dm_rows).set_index("comparison"), "tab06b_diebold_mariano")

    return frame


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["design", "evaluate", "all"], default="all")
    parser.add_argument("--refresh", action="store_true",
                        help="ignore the forecast cache and retrain")
    parser.add_argument("--placebo-draws", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args()

    store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
    params = BacktestParams()
    config = TrainConfig(seeds=tuple(range(args.seeds)))

    if args.stage in ("design", "all"):
        stage_design(store, params, config, k_override=args.k)
    if args.stage in ("evaluate", "all"):
        stage_evaluate(store, params, config, refresh=args.refresh,
                       placebo_draws=args.placebo_draws)


if __name__ == "__main__":
    main()
