# Post-Freeze Deviations Log (Rule 8)

*(Per Section 3 Rule 8: Once a locked window is opened, `config/v3_freeze.yaml` never changes. Any bug discovered afterward is fixed and logged here with before-and-after numbers for every affected window.)*

- **DEV-001 (WP6 robustness, 2026-12-03 — Early-sample data alignment on `BACKWARD`, freeze unchanged):**
  * `config/v3_freeze.yaml` was NOT modified (SHA-256 unchanged: `06479df17f30570c0bc4bd4fd22f632e0d43991adc9a55f3105928c58100ba38`).
  * In the initial WP6 robustness run (`run_v3_robustness.py`), two non-headline `BACKWARD` variants returned `NaN` for `ΔIR(B−A)`:
    1. `econ_ff5_mom`: `rebalance_dates` from `1965-07-01` was offset by 1–2 trading days from Cell A's `1965-01-04` quarterly schedule, leaving an empty date intersection for `bootstrap_delta_ir` (`Before: ir_va_A=+0.103, ir_va_B=+0.252, delta_ir_BA=NaN`). Aligning `rebs_e = rebs_froz[rebs_froz >= 1965-07-01]` produced **`After: ir_va_A=+0.103, ir_va_B=+0.304, delta_ir_BA=+0.201 (p=0.354)`**.
    2. `u49_K4`: Six Ken French 49-industry portfolios (`Soda`, `Hlth`, `FabPr`, `Guns`, `Gold`, `Softw`) have missing monthly firm-count/size weights prior to `1969-07-01`, causing `NaN` cap weights (`Before: ir_va_A=NaN, ir_va_B=NaN, delta_ir_BA=NaN`). Starting `u49_K4` on `BACKWARD` at the first complete cap-weight date (`1969-07-01`) produced **`After: ir_va_A=-0.096, ir_va_B=-0.080, delta_ir_BA=+0.016 (p=0.924)`**.
  * Both prior and corrected runs remain recorded in `results/v3/spec_registry.csv` per Rule 7.

## WP13 (2026-12-06)
- Overlay placebo count: the pre-registration (f249d14) estimated "137 shifts for 140 dates". The last cached forecast date has no complete 63-day holding period, so 139 quarters remain and `admissible_shifts(139, 63)` gives 136 shifts. The rule ("every admissible shift") was applied unchanged; only the parenthetical count differed.
- Positive-control Stage 2 placebos used every third admissible shift for h = 21, as pre-registered: 136 draws on 1965-1999 and 56 draws on 2010-2024.
