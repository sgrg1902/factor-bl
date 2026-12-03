# Architectural and Methodological Decisions (ADR Log)

## ADR-001: Provenance of Freeze Files (2026-12-03)
* **`config/design_freeze.yaml`** (written 2026-10-30): Genuine pre-registration for the M7 capstone (primary forecaster: 3-seed LSTM on CPU, $K=3$, weekly horizon $h=5$, design sample 2000–2009, evaluation sample 2010–2024).
* **`config/publication_freeze.yaml`** (written 2026-11-25 at 20:09): Post-hoc record written *after* `diagnostic_sweep.py` generated `diag_transmission_*.csv` at 18:55 on 2026-11-25 on the 2010–2024 sample. It is an archival log of the exploratory V2 run and must never be described as a pre-registration.
* **`config/v3_freeze.yaml`** (upcoming, WP4): Mechanical pre-registration produced solely from the 2000–2009 `SELECTION` window under the rules in `V3_REVISION_PLAN.md` (WP3 and Section 2.2), locked before any locked window (`BACKWARD`, `FORWARD`, `RETEST`) is evaluated in V3.

## ADR-002: V2 Archival Snapshot (2026-12-03)
* `results/tables/` copied verbatim to `results/v2_snapshot/tables/`.
* `report_pub/manuscript_v2.pdf` and `../Group17865_Publication_V2.pdf` verified identical with MD5 `a3766c5181b6dc971a2994f80e3df96f`.
* Full V2 working tree committed on `publication-v2` (`06be09a`) and tagged `v2-as-circulated`. Branch `v3` created from `v2-as-circulated`.

## ADR-003: Owner Decisions D1–D4 (2026-12-03)
* **D1 (Track 2 / LLM views):** Cut from the V3 manuscript (WP9 Option A). Track 2 scripts moved to `track2/`, all Track 2 claims removed from manuscript and listed only as future work. No LLM API calls made in V3.
* **D2 (Forecaster scope):** Core set = Ridge, LSTM (pre-registered M7 primary; 1 seed first pass, 3 seeds final), PatchTST/iTransformer-lite, System-One 7-Bin. Secondary = DF-BL, TS-JEPA, Chronos-Bolt-Small (TS-JEPA and Chronos-Bolt carry zero weight in `BACKWARD` claims; primary forecaster chosen from the core set only in WP3.2).
* **D3 (Remote repository):** Private GitHub repository created at `https://github.com/Seqaeon/factor-bl` (`origin`), with `.gitignore` excluding `data/raw/`, `results/cache/`, `.env*`, and LaTeX build auxiliaries.
* **D4 (Freeze approval):** Advance approval to commit `config/v3_freeze.yaml`, write its SHA-256 to `results/v3/FREEZE_SHA256`, report a concise summary, and proceed to WP5 provided every frozen choice follows WP3 and Section 2.2 mechanically without manual override or locked-window leakage.

## ADR-004: Early-Sample Data Audit and Fixed Rolling Training Window (WP2, 2026-12-03)
* **Early-sample coverage (1955-01-03 to 1970-12-31):** Verified 30-industry daily returns (4,003 days × 30 cols: 0 missing values), monthly firm counts and average firm sizes (0 missing values, 0 zeros), daily cap weights over 1955–2009 (0 NaN rows, all row sums = 1.000000), and `FRED_DTB3.csv` (starts 1954-01-04, 4,000 non-null entries in 1955–1970). Industry portfolios before July 1962 contain NYSE stocks only; documented for `BACKWARD` interpretation.
* **Economic factors early coverage:** `F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` starts `1963-07-01` (whereas Momentum starts `1926-11-03`). Consequently, WP6 economic-factor mimicking robustness on `BACKWARD` starts at `1965-07-01` once 504 trading days of FF5 history are available.
* **Fixed rolling training window (WP2.3):** V2's first quarterly fit (`2008-12-31`, loading from `2000-01-03`) used 9.0 years (`2,263` trading days) before expanding to 10 years (`2,520` days). To give every V3 window (`SELECTION`, `BACKWARD`, `RETEST`, `FORWARD`) identical training history length, all V3 forecasters use a fixed rolling window of **`train_days = 2268`** (9.0 trading years = `9 * 252` days), starting data reads at `1955-01-03` so the first `BACKWARD` refit (`1964-12-31`) has a full 9+ years of history.

## ADR-005: Mechanical WP3 SELECTION Choices and WP8.2 Placebo Diagnosis (2026-12-03)
* **Primary forecaster (WP3.2):** Selected strictly from the core set on `SELECTION` (2000–2009) by highest mean date-clustered Clark–West t-statistic across `h in {5, 21, 63}` and asset/factor targets: **`ridge` (`0.829`)** > `patch_itransformer` (`0.525`) > `sys1_dist` (`0.508`) > `lstm` (`0.244`).
* **Shared horizon & per-cell 1-SE settings (WP3.4):** From the 192-config grid (`768` cell runs logged to `results/v3/spec_registry.csv`), **`h* = 63` trading days (quarterly)** maximised `0.5 * (best_IR_A + best_IR_B)` (`+1.003` vs `+0.643` for `h=5` and `+0.468` for `h=21`). Applying the per-cell 1-SE lowest-turnover rule yielded `scale_omega_by_tau = False` across all four cells:
  * Cell A: `center_on_pi=False, drop_f1=True (no-op for A), slope_shrink=False, kappa=1.0` (`IR(VA) = +0.484`, turnover `0.1558`, 34/39 quarters).
  * Cell B: `center_on_pi=True, drop_f1=False, slope_shrink=True, kappa=0.0` (`IR(VA) = +0.892`, turnover `0.2767`, 39/39 quarters, eff. DoF `0.1802`).
  * Cell C: `center_on_pi=True, drop_f1=False, slope_shrink=False, kappa=0.25` (`IR(VA) = +0.661`, turnover `0.0450`, 37/39 quarters).
  * Cell D: `center_on_pi=True, drop_f1=False, slope_shrink=True, kappa=0.5` (`IR(VA) = +0.853`, turnover `0.2926`, 39/39 quarters).
* **Matched controls (WP3.5):** Because Cell A selected `kappa=1.0` with lower turnover (`0.1558`) than Cell B (`0.2767`), `A*` matched Cell B's turnover at `omega_scale = 0.3523` (achieved `0.2743`, within 0.9%); `A_dof` matched Cell B's effective DoF (`0.1802`) at `omega_scale = 11.0400` (achieved `0.1791`, within 0.6%).
* **Pre-freeze WP8.2 placebo diagnosis (WP3.6):** No code bug in `src/backtest.py` or `src/placebo.py`. Two economic mechanisms explain placebo nonzero means:
  1. At weekly frequency (`h=5`, Stage II `kappa=0.25` on `SELECTION`), Cell A trades 314.2 weeks under noise (`+72.0 bps/yr` excess cost drag) vs Cell B's 35.3 weeks (`+1.2 bps/yr`), mechanically pulling Cell A net IR(VA) down by `0.18` relative to gross IR (`+0.168` → `-0.016`) and creating a `+0.124` ΔIR head start for Cell B (`+0.184` in V2 on 2010–2024).
  2. Under long-only simplex constraints, random or uncentered (`center_on_pi=False`) tilts mechanically shift weight away from large-cap equilibrium weights toward smaller industries. In 2000–2009 (Dot-Com + GFC), equal/small-weight outperformed cap-weight, giving uncentered `A` (`+49.1 bps/yr` gross VA) and `A*` (`+252.4 bps/yr` gross VA) positive zero-skill placebo means, whereas in 2010–2024 (mega-cap dominance) the same drift reinforced negative gross VA. Both mechanisms make circular-shift placebo benchmarking mandatory.

## ADR-006: Immutable WP5 Confirmatory Verdict — Outcome γ (2026-12-03)
* Confirmatory windows opened in strict order (`BACKWARD` → `FORWARD` → `RETEST`) against frozen SHA-256 `06479df17f30570c0bc4bd4fd22f632e0d43991adc9a55f3105928c58100ba38` (`ridge`, `h* = 63`).
* `evaluate_decisions.py` mechanical verdict on `BACKWARD` (1965–1999):
  * **H0-F:** **PASS** (asset date-clustered CW `t = 2.597, p = 0.0047`, OOS $R^2 = +2.746\%$; factor CW `t = 2.576, p = 0.0050`, OOS $R^2 = +2.760\%$).
  * **H1:** **FAIL** (`ΔIR(B−A) = −0.008`, 95% CI `[−0.351, +0.329]`, `p = 0.935`; 28.5th percentile of 137 circular shifts, placebo mean `+0.069`, `p95 = +0.351`, `emp_p = 0.7174`).
  * **H1-C:** **FAIL** (`ΔIR(B−A*) = −0.059`, 25.5th percentile, `p95 = +0.371`, `emp_p = 0.7464`).
  * **H1b:** **FAIL** for both Cell A (`+0.166`, `emp_p = 0.2536`) and Cell B (`+0.158`, `emp_p = 0.4348`).
  * **Robustness:** ROB1 FAIL (1/3 sub-periods > placebo mean), ROB2 FAIL (LOYO min `−0.066` vs placebo median `+0.078`), ROB3 PASS (ex-crash `ΔIR = +0.079`).
  * **Outcome:** **GAMMA** (*"Forecast skill that does not pay: where Black–Litterman portfolios lose the value of machine-learning views"*). Target Elsevier journal: *Finance Research Letters*.

## ADR-007: WP12 Post-Review Revision & Target Venue Change to JPM (2026-12-03)
* Following independent post-WP11 audit, the owner elected to keep full manuscript length (~4,500 words) and reformat for ***The Journal of Portfolio Management*** (JPM) rather than cutting to a <2,500-word *Finance Research Letters* letter.
* `config/v3_freeze.yaml` (SHA-256 `06479df17f30...`) remains completely untouched. All WP12 runs (cross-sectional IC, per-factor $R^2$, Welch–Goyal historical-mean benchmark, VA beta-timing decomposition, corrected independent-view breadth, matched-centring robustness, and ex-post turnover-matched controls $A^*_{\text{ex-post}}$) are exploratory post-freeze analyses logged to `results/v3/spec_registry.csv`.
* Generative AI disclosure updated to accurately state AI agent assistance in coding, experiment execution, table/macro automation, and initial drafting under human design, verification, and full authorship responsibility.




