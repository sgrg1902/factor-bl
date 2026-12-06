"""WP5 mechanical decision evaluator.

Reads ``config/v3_freeze.yaml`` and ``results/v3/confirm_BACKWARD.json`` (plus
RETEST and FORWARD if present) and prints immutable PASS / FAIL verdicts for
H0-F, H1, H1-C, H1b, and every pre-registered robustness condition, plus the
Section 2.3 paper outcome (alpha, beta, gamma, or delta).

Per WP5: Neither the agent nor the owner overrides this script's output; quote
its output unchanged in the manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT / "results" / "v3"
FREEZE_PATH = ROOT / "config" / "v3_freeze.yaml"

OUTCOME_TITLES = {
    "alpha": "Factor-level machine-learning views in Black-Litterman: evidence from a pre-registered design and a pre-sample test",
    "beta": "Fewer views, fewer trades: factor-level views as turnover control for noisy return forecasts",
    "gamma": "Forecast skill that does not pay: where Black-Litterman portfolios lose the value of machine-learning views",
    "delta": "Forecast skill that does not pay: where Black-Litterman portfolios lose the value of machine-learning views",
}


def evaluate() -> dict:
    freeze = yaml.safe_load(FREEZE_PATH.read_text())
    bw = json.loads((V3_DIR / "confirm_BACKWARD.json").read_text())

    # H0-F: asset AND factor forecasts beat zero benchmark (date-clustered CW, one-sided p < 0.05)
    p_a = float(bw["forecast_tests"]["asset"]["cw_p_clustered"])
    p_f = float(bw["forecast_tests"]["factor"]["cw_p_clustered"])
    h0f_pass = (p_a < 0.05) and (p_f < 0.05)

    # H1: observed dIR(B-A) exceeds 95th percentile of full circular-shift placebo
    pl_h1 = bw["placebo"]["delta_ir_BA"]
    h1_pass = float(pl_h1["observed"]) > float(pl_h1["p95"])

    # H1-C: observed IR(B) - IR(A*) exceeds 95th percentile of its own placebo
    pl_h1c = bw["placebo"]["delta_ir_BAstar"]
    h1c_pass = float(pl_h1c["observed"]) > float(pl_h1c["p95"])

    # H1b (secondary): each cell's IR(VA) exceeds 95th percentile of its own placebo
    pl_a = bw["placebo"]["ir_va_A"]
    pl_b = bw["placebo"]["ir_va_B"]
    h1b_a_pass = float(pl_a["observed"]) > float(pl_a["p95"])
    h1b_b_pass = float(pl_b["observed"]) > float(pl_b["p95"])

    # Robustness condition 1: dIR - placebo_mean > 0 in at least 2 of 3 BACKWARD sub-periods
    pl_mean = float(pl_h1["mean"])
    sub_pos = sum(1 for sp in bw["subperiods"].values() if (float(sp["delta_ir_BA"]) - pl_mean) > 0.0)
    rob_sub_pass = sub_pos >= 2

    # Robustness condition 2: dropping any single calendar year leaves dIR > placebo median
    pl_med = float(pl_h1["p50"])
    loyo_min = min(bw["leave_one_year_out_delta_ir"].values())
    rob_loyo_pass = float(loyo_min) > pl_med

    # Robustness condition 3: dIR stays positive after rule-defined crash windows removed
    ex_crash_dir = float(bw["crash_analysis"]["delta_ir_BA_ex_crash"])
    rob_crash_pass = np.isfinite(ex_crash_dir) and (ex_crash_dir > 0.0)

    rob_all_pass = rob_sub_pass and rob_loyo_pass and rob_crash_pass

    if not h0f_pass:
        outcome = "delta"
    elif h1_pass and h1c_pass and rob_all_pass:
        outcome = "alpha"
    elif h1_pass and not h1c_pass:
        outcome = "beta"
    else:
        outcome = "gamma"

    lines = [
        "=== V3 CONFIRMATORY DECISION VERDICT (BACKWARD: 1965-1999) ===",
        f"Freeze SHA-256 : {bw['freeze_sha256']}",
        f"Forecaster     : {bw['primary_forecaster']} | Horizon: h={bw['horizon']}",
        f"H0-F (CW p<0.05 asset & factor) : {'PASS' if h0f_pass else 'FAIL'} "
        f"(asset p={p_a:.4f}, factor p={p_f:.4f})",
        f"H1   (dIR(B-A) > placebo p95)   : {'PASS' if h1_pass else 'FAIL'} "
        f"(obs={pl_h1['observed']:+.3f}, p95={pl_h1['p95']:+.3f}, mean={pl_h1['mean']:+.3f}, "
        f"pct={pl_h1['percentile']:.1f}%, emp_p={pl_h1['empirical_p']:.4f})",
        f"H1-C (dIR(B-A*) > placebo p95)  : {'PASS' if h1c_pass else 'FAIL'} "
        f"(obs={pl_h1c['observed']:+.3f}, p95={pl_h1c['p95']:+.3f}, mean={pl_h1c['mean']:+.3f}, "
        f"pct={pl_h1c['percentile']:.1f}%, emp_p={pl_h1c['empirical_p']:.4f})",
        f"H1b  (Cell A > placebo p95)     : {'PASS' if h1b_a_pass else 'FAIL'} "
        f"(obs={pl_a['observed']:+.3f}, p95={pl_a['p95']:+.3f}, emp_p={pl_a['empirical_p']:.4f})",
        f"H1b  (Cell B > placebo p95)     : {'PASS' if h1b_b_pass else 'FAIL'} "
        f"(obs={pl_b['observed']:+.3f}, p95={pl_b['p95']:+.3f}, emp_p={pl_b['empirical_p']:.4f})",
        f"ROB1 (sub-periods >= 2/3)       : {'PASS' if rob_sub_pass else 'FAIL'} ({sub_pos}/3 > placebo mean {pl_mean:+.3f})",
        f"ROB2 (LOYO min > placebo p50)   : {'PASS' if rob_loyo_pass else 'FAIL'} (min={loyo_min:+.3f}, p50={pl_med:+.3f})",
        f"ROB3 (ex-crash dIR > 0)         : {'PASS' if rob_crash_pass else 'FAIL'} (ex_crash={ex_crash_dir:+.3f})",
        f"OUTCOME (Section 2.3)           : {outcome.upper()}",
        f"WORKING TITLE                   : {OUTCOME_TITLES[outcome]}",
    ]
    verdict_text = "\n".join(lines)
    print(verdict_text)

    out = {
        "outcome": outcome,
        "working_title": OUTCOME_TITLES[outcome],
        "verdicts": {
            "H0_F": h0f_pass, "H1": h1_pass, "H1_C": h1c_pass,
            "H1b_A": h1b_a_pass, "H1b_B": h1b_b_pass,
            "ROB1_subperiods": rob_sub_pass, "ROB2_loyo": rob_loyo_pass,
            "ROB3_ex_crash": rob_crash_pass, "ROB_all": rob_all_pass,
        },
        "verdict_text": verdict_text,
    }
    (V3_DIR / "decision_verdict.json").write_text(json.dumps(out, indent=2))
    (V3_DIR / "decision_verdict.txt").write_text(verdict_text + "\n")
    return out


if __name__ == "__main__":
    evaluate()
