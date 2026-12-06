# WP13 Pre-Registration: Market-Timing Overlay and Cross-Sectional Positive Controls

Status: written and committed before any WP13 quantity was computed. The frozen
V3 configuration (`config/v3_freeze.yaml`, SHA-256 prefix 06479df17f30) is not
modified. Every WP13 result is exploratory and post-freeze, because the
1965-01-04 to 1999-12-31 window (BACKWARD) has already been opened for H0-F and
H1. Results are reported whatever their sign.

No WP13 number (overlay CER, market-forecast R2, positive-control IC, or any
backtest) has been computed before this file was committed. The commit hash of
this file is the timestamp of the design.

## Experiment 1: Market-timing overlay (referee item 4)

Question: the frozen Ridge forecasts carry market-timing accuracy (Factor 1
out-of-sample R2 of +5.2% against the historical mean on BACKWARD) that a fully
invested Black-Litterman portfolio cannot use. Does that accuracy pay when it is
routed into a stock/T-bill timing sleeve?

Inputs (all cached or raw, no retraining):
- `results/cache/v3_backward_ridge_asset_u30_k3_h63.pkl` and
  `results/cache/v3_backward_ridge_factor_u30_k3_h63.pkl` (quarterly forecasts).
- The 30-industry panel (`DataStore.panel(30)`, data start 1955-01-03), its daily
  cap weights, DTB3 risk-free rate, and the quarterly PCA bases rebuilt with
  `build_bases(panel, retrain, 3, 504)` exactly as in `run_v3_wp12.py`.

Market return: the cap-weighted 30-industry portfolio. Its daily excess return
is `sum_i w_{i,t-1} * excess_{i,t}` using the panel's point-in-time weights.
The holding-period excess return after rebalance date t is the compounded
63-day market total return minus the compounded 63-day risk-free return.

Signals (two, fixed in advance):
- S1 (Factor 1 signal): m_t = w_mkt,t' P_t^+ [f1_t, 0, 0]', where P_t^+ is the
  pseudo-inverse of the factor basis in force at t and f1_t is the Ridge
  Factor 1 forecast.
- S2 (asset signal): m_t = w_mkt,t' r_t, the cap-weighted mean of the 30 Ridge
  industry forecasts.

Comparison investor (HM): same rule with m_t replaced by the causal expanding
historical mean of non-overlapping 63-day market excess returns observed up to
t, from 1955-01-03 (same construction as `build_causal_hist_mean_benchmark`).

Allocation rule (Campbell and Thompson 2008; Rapach, Strauss and Zhou 2010):
- e_t = clip(m_t / (gamma * s2_t), lo, hi), gamma = 3.
- s2_t = variance of the trailing 252 daily market excess returns up to t, times 63.
- Primary bounds [lo, hi] = [0, 1.5]; secondary bounds [0, 1].
- Remainder in T-bills. Borrowing above 1.0 is at the T-bill rate.
- Cost: 10 bp one-way on |e_t - e_{t-1}^drift|, where e_{t-1}^drift is the
  previous equity weight after a quarter of relative drift. First quarter costs
  |e_t - 0| are excluded for both investors.
- Quarterly excess return of the sleeve: e_t * mkt_excess_{t,t+63} - cost_t.

Metric: annualised certainty-equivalent return gain
  CER = 4 * (mean(r) - (gamma / 2) * var(r)),  gain = CER(signal) - CER(HM),
in bps per year. Annualised Sharpe ratios of both investors are also reported.

Inference: circular-shift placebo. Roll the signal series m_t by s quarters
(np.roll along time, index unchanged) for every s in
`admissible_shifts(n_obs, 63)` (137 shifts for 140 dates); the variance s2_t,
HM forecast, and returns stay aligned to their own dates. Empirical p =
(count(gain_shift >= gain_obs) + 1) / (N + 1). Holm adjustment across S1 and S2.
A stationary-bootstrap 95% interval (10,000 draws, Politis-White block length)
on the quarterly CER-gain contributions is reported descriptively.

Decision rule (BACKWARD, primary bounds [0, 1.5]):
- PASS if at least one signal has gain > 0 and Holm-adjusted empirical p < 0.05.
- FAIL otherwise.
Secondary (reported, no decision weight): bounds [0, 1]; RETEST 2010-2024 and
FORWARD 2025-2026 with the same code and cached forecasts.

Kill criterion: no further variants (gamma, bounds, variance window, signal
definitions, horizons) are run after the results are seen, pass or fail.

What each outcome changes in the paper:
- PASS: the message becomes that the budget constraint blocks market-timing
  accuracy and that it pays when routed outside the optimiser; title option
  "Where Forecast Skill Belongs".
- FAIL: the message becomes that the forecasts are statistically accurate but
  neither channel monetises them after costs; title option "Accurate Forecasts
  Without Portfolio Value".

Noise floor: the paper's beta-timing IR of +0.331 over 35 years implies a
t-statistic near 1.96, so the result is expected to be borderline.

## Experiment 2: Cross-sectional positive controls (referee item 2)

Question: the frozen Ridge has cross-sectional IC +0.0043 (t = +0.19) on
BACKWARD, so H1 compared two view structures with no cross-sectional skill to
deploy. Is cross-sectional industry skill available in this universe and window
to a forecaster built for it, and if so, does the view structure matter?

Note on Rapach, Strauss, Tu and Zhou (2019): the full text was not available
(paywalled) when this design was written. PC-1 below is a lasso forecaster in
their style built from the abstract-level description (lasso on lagged returns
of all industries, monthly horizon). It is not a replication and will not be
described as one.

PC-1 (lasso, lagged industry returns):
- Horizon h = 21 trading days; rebalance and forecast every 21 trading days
  (`rebalance_dates` at 21-day spacing) over BACKWARD.
- Predictors: the previous 21-day compounded excess return of each of the 30
  industries (30 predictors), standardised on the training sample.
- Target: each industry's next 21-day compounded excess return (one model per
  industry).
- Estimator: `sklearn.linear_model.LassoLarsIC(criterion="aic")` per industry,
  intercept fitted.
- Training sample: all non-overlapping 21-day blocks ending strictly at or before
  the forecast date minus the 21-day embargo, from 1955-01-03 (expanding). Refit
  at every forecast date.

PC-2 (Ridge trained on cross-sectional returns):
- Identical to the frozen Ridge (`RidgeForecaster`, lookback 60 days of all 30
  industries' daily excess returns, h = 63, fixed rolling 2268-day window,
  embargo 63, alpha grid 1e1..1e5 chosen on validation MSE, quarterly refit).
- Only change: the daily excess returns used to form the targets are demeaned
  across the 30 industries each day before the 63-day targets are compounded.
  Inputs are unchanged.

Stage 1 test (both forecasters, BACKWARD): mean per-date cross-sectional IC
across 30 industries (`cross_sectional_ic` in `run_v3_wp12.py`) with its
t-statistic. One-sided p from the t-distribution, Holm-adjusted across PC-1 and
PC-2. A forecaster passes Stage 1 if mean IC > 0 and Holm-adjusted p < 0.05.

Stage 2 (run only for forecasters that pass Stage 1): view-structure test with
identical information.
- Cell A (asset views) and Cell C (the same asset forecasts expressed as K = 3
  factor views, Q = P r), both with matched centring: center_on_pi = True,
  slope_shrink = True, tc_hurdle_mult = 0, drop_f1 = False, scale_omega_by_tau =
  False, omega_scale = 1. All other parameters from the freeze (lambda 2.5,
  tau 0.05, cap 0.25, long-only, 10 bp, omega window 12 / minimum 6), horizon set
  to the forecaster's h.
- Report each cell's IR(VA) against its neutral control and the contrast
  Delta IR(C - A) with stationary-bootstrap 95% bounds and a circular-shift
  placebo (all admissible shifts for h = 63; step = 3 for h = 21).
- Stage 2 is descriptive. No pass/fail threshold; the sign, size and placebo
  percentile of Delta IR(C - A) are reported.

Stage 1 outcomes:
- At least one passes: cross-sectional skill was available; the frozen Ridge's
  zero cross-sectional IC reflects its training target or horizon. Stage 2 gives
  the first test of view structure with skill present.
- Neither passes: cross-sectional skill is absent at these horizons even for
  forecasters built for it, which strengthens the null. Stage 2 is not run.

Kill criterion: no additional positive-control forecasters, horizons, tuning
rules or predictor sets are added after Stage 1 results are seen.

## Compute and logging

CPU only (Ridge, lasso, cached forecasts). New forecasts are cached under
`results/cache/wp13_*.pkl`; Stage 2 backtests are logged to
`results/v3/spec_registry.csv` with family `wp13`. All WP13 outputs go to
`results/v3/wp13_*.json`.

## Addendum A (2026-12-06): PC-1 on the 2010-2024 window (RETEST)

Written after the BACKWARD results of Experiments 1 and 2 were seen (commit
7696821) and before any PC-1 forecast or backtest on 2010-01-04 to 2024-12-31
was computed.

Question: does the cross-sectional skill of PC-1 found on 1965-1999, and the
view-structure result of Stage 2, carry over to a later window that PC-1 has
never been run on?

Design: identical PC-1 specification (LassoLarsIC(aic) per industry on the
previous 21-day returns of all 30 industries, expanding non-overlapping 21-day
blocks from 1955-01-03, 21-day embargo, refit at every 21-day forecast date)
and identical Stage 2 settings (Cell A versus Cell C, matched centring,
slope shrinkage, no hurdle, 10 bp, placebo step 3). Nothing is retuned.

Tests:
- Stage 1 (decision): mean per-date cross-sectional IC over RETEST, one-sided
  t-test, PASS if mean IC > 0 and p < 0.05 (single test, no adjustment).
- Stage 2 (descriptive, run regardless of Stage 1): IR(VA) of Cell A and Cell C
  with placebo percentiles, Delta IR(C - A) with bootstrap bounds and placebo
  percentile.

Interpretation fixed in advance:
- Stage 1 PASS: ranking skill from cross-industry lead-lag is not specific to
  1965-1999; the paper reports both windows.
- Stage 1 FAIL: the skill is era-dependent (consistent with post-publication
  decay of industry lead-lag effects); the paper reports this as a limitation
  and keeps the 1965-1999 positive control as evidence that the pipeline can
  monetise ranking skill when it exists.
- The view-structure claim is stated as "no detectable difference" only if
  Delta IR(C - A) bootstrap bounds include zero in every window where Stage 2
  is run.

Kill criterion: no other windows, horizons, or forecasters are added.
