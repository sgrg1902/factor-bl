"""WP4: Generate ``config/v3_freeze.yaml`` and ``results/v3/FREEZE_SHA256``
mechanically from the WP3 SELECTION outputs and Section 2.2 hypotheses."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.data_loader import DataStore
from src.sample_lock import WINDOWS, file_sha256

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
V3_DIR = ROOT / "results" / "v3"
FREEZE_PATH = ROOT / "config" / "v3_freeze.yaml"
HASH_PATH = V3_DIR / "FREEZE_SHA256"

# Copied word-for-word from Section 2.2 of V3_REVISION_PLAN.md
PRE_REGISTERED_HYPOTHESES_VERBATIM = """\
- H0-F (primary, forecast level). The frozen forecaster's asset and factor forecasts beat the benchmark forecast defined in the M4 design, as implemented in `src/evaluation.py`. The test is date-clustered Clark–West, one-sided, p < 0.05, run separately in each window. Diebold–Mariano statistics are tabulated as well.
- H1 (primary, portfolio level, decided on the BACKWARD window). Observed ΔIR(B−A) exceeds the 95th percentile of the full circular-shift placebo distribution.
- H1-C (required before claiming that factor structure matters). IR(VA) of Cell B minus IR(VA) of A* exceeds the 95th percentile of that contrast's own placebo distribution. A* is the turnover-matched asset-view control frozen in WP3.5.
- H1b (secondary). Each cell's IR(VA) exceeds the 95th percentile of that cell's own placebo distribution.
- H2 (exploratory). The cross cells C and D, as defined in the M4 design report.
- H3 (exploratory). The value added of factor views is concentrated in rebound periods after crashes (the mechanism in Daniel and Moskowitz 2016), with crash windows defined by the rule in WP8.3.

A positive H1 claim also requires robustness conditions, all declared in advance:

- ΔIR minus the placebo mean is positive in at least two of the three BACKWARD sub-periods (1965–1976, 1977–1988, 1989–1999).
- Dropping any single calendar year leaves ΔIR above the placebo median.
- ΔIR stays positive after the rule-defined crash windows are removed."""


def build_freeze() -> dict:
    chosen = json.loads((V3_DIR / "selection_chosen.json").read_text())
    store = DataStore(RAW, "1955-01-03", "2009-12-31")

    h = int(chosen["horizon"])
    om_min = max(6, min(26, int(round(130 / h))))
    om_win = max(12, min(52, int(round(260 / h))))

    cells_clean = {}
    for c in ("A", "B", "C", "D"):
        cd = chosen["cells"][c]
        cells_clean[c] = {
            "scale_omega_by_tau": bool(cd["scale_omega_by_tau"]),
            "center_on_pi": bool(cd["center_on_pi"]),
            "drop_f1": bool(cd["drop_f1"]),
            "slope_shrink": bool(cd["slope_shrink"]),
            "tc_hurdle_mult": float(cd["tc_hurdle_mult"]),
            "omega_scale": 1.0,
            "selection_spec_id": cd["picked_spec_id"],
            "selection_ir_va": float(cd["ir_va"]),
            "selection_mean_turnover": float(cd["mean_turnover"]),
            "selection_eff_dof": float(cd["eff_dof"]),
        }

    ms = chosen["matched_controls"]["A_star"]
    md = chosen["matched_controls"]["A_dof"]

    freeze = {
        "version": "v3",
        "selection_window": ["2000-01-03", "2009-12-31"],
        "primary_forecaster": chosen["forecaster"],
        "forecaster_sets": {
            "core": ["ridge", "lstm", "patch_itransformer", "sys1_dist"],
            "secondary": ["df_bl", "ts_jepa", "chronos_bolt_small"],
            "backward_excluded_from_claims": ["ts_jepa", "chronos_bolt_small"],
        },
        "training_window_rule": {
            "type": "fixed_rolling",
            "train_days": int(chosen["train_days"]),
            "lookback": 60,
            "embargo": h,
            "retrain_frequency": "quarterly",
            "lstm_device": "cuda",
            "lstm_seeds": [0, 1, 2],
        },
        "horizon": h,
        "universe": 30,
        "k_factors": 3,
        "omega_window": om_win,
        "omega_minimum": om_min,
        "lam": 2.5,
        "tau": 0.05,
        "cap": 0.25,
        "long_only": True,
        "cells": cells_clean,
        "matched_controls": {
            "A_star": {
                "lever": ms["lever"],
                "omega_scale": float(ms["omega_scale"]),
                "tc_hurdle_mult": float(ms["tc_hurdle_mult"]),
                "selection_spec_id": ms["spec_id"],
                "selection_achieved_turnover": float(ms["achieved_turnover"]),
            },
            "A_dof": {
                "lever": md["lever"],
                "omega_scale": float(md["omega_scale"]),
                "tc_hurdle_mult": float(md["tc_hurdle_mult"]),
                "selection_spec_id": md["spec_id"],
                "selection_achieved_dof": float(md["achieved_dof"]),
            },
        },
        "cost_model": {
            "primary_bp": 10.0,
            "backward_sensitivity_bp": [25.0, 50.0],
        },
        "placebo_design": {
            "backward_step": 1,
            "other_windows_step": 2 if h == 5 else 1,
            "min_shift_weekly": 26,
            "min_shift_monthly": 6,
            "min_shift_quarterly": 2,
        },
        "bootstrap": {
            "method": "stationary_politis_romano",
            "n_boot": 10000,
            "block_length_rule": "politis_white_2004_patton_2009",
            "ci_and_p_from_same_uncentred_draws": True,
            "seed": 0,
        },
        "backward_subperiods": [
            {"name": "1965-1976", "start": "1965-01-04", "end": "1976-12-31"},
            {"name": "1977-1988", "start": "1977-01-03", "end": "1988-12-30"},
            {"name": "1989-1999", "start": "1989-01-03", "end": "1999-12-31"},
        ],
        "crash_window_rule": {
            "drawdown_threshold": -0.20,
            "high_lookback_weeks": 52,
            "post_trough_extension_weeks": 26,
            "market_series": "F-F_Research_Data_Factors_daily (Mkt-RF + RF)",
        },
        "windows": {k: {"start": v[0], "end": v[1], "locked": v[2]} for k, v in WINDOWS.items()},
        "pre_registered_hypotheses": PRE_REGISTERED_HYPOTHESES_VERBATIM,
        "raw_inputs_sha256": store.manifest(),
    }

    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    V3_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(yaml.safe_dump(freeze, sort_keys=False, allow_unicode=True))
    digest = file_sha256(FREEZE_PATH)
    HASH_PATH.write_text(digest + "\n")
    print(f"Wrote {FREEZE_PATH}")
    print(f"SHA-256 -> {HASH_PATH}: {digest}")
    return freeze


if __name__ == "__main__":
    build_freeze()
