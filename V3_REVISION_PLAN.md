# V3 revision plan: factor-level views in the Black–Litterman model

Prepared 2026-12-03 for the AI agent that will run the experiments. The owner, Haastrup Jim, supervises and decided the open questions on 2026-12-03 (Section 0).

The plan responds to the assessment of `Group17865_Publication_V2.pdf` (identical to `report_pub/manuscript_v2.pdf`). That assessment concluded the manuscript cannot be submitted: its headline settings were chosen on the test sample, its significant results come mostly from 2020, its main statistic favours whichever cell trades less, adverse results are missing, and the LLM results come from a parser fallback. Section 5 maps every issue to the work package that resolves it.

## 0. How to use this plan

Read Sections 1 to 3 before touching code. Section 4 lists the work packages in execution order; each names the issues it closes, the steps, and the condition that marks it done. Section 6 covers compute on this machine. Section 7 is a prompt you can give the agent.

The owner decided D1 to D4 on 2026-12-03 (next subsection), so the agent does not stop at those points. It still stops for any decision this plan does not cover. No locked sample window may be evaluated until `config/v3_freeze.yaml` is committed under the conditions of D4.

### Owner decisions (2026-12-03)

| ID | Decision | What the agent does |
|---|---|---|
| D1 | Cut the LLM track (Track 2). | Follow WP9 option A. Move the Track 2 scripts to `track2/`, remove every Track 2 claim from the manuscript, and list it as future work. Make no OpenRouter or other LLM API calls. |
| D2 | Run every forecaster in this plan except the LLM views. | The core set is Ridge, LSTM (pre-registered M7 primary; 3 seeds), PatchTST/iTransformer-lite and System-One. DF-BL, TS-JEPA and Chronos-Bolt also run. They are secondary in every window, TS-JEPA and Chronos-Bolt carry no weight in BACKWARD claims (Rule 9), and the forecaster selection rule in WP3.2 picks the primary forecaster from the core set only. |
| D3 | Create a private remote repository. | Create a private GitHub repository under the owner's account with `gh repo create --private`, add it as `origin`, and push `main`, `publication-v2`, `v3` and the tag `v2-as-circulated`. Before every push, confirm that `.gitignore` keeps out `data/raw/`, `results/cache/`, `.env` files and any API keys. Record the URL in `DECISIONS.md` for the code-availability statement. |
| D4 | The freeze is approved in advance. | After WP4, commit `config/v3_freeze.yaml`, write its sha256 to `results/v3/FREEZE_SHA256`, show the owner a short summary of the frozen choices, and continue to WP5 without waiting. This approval covers only a freeze produced mechanically by the rules in WP3 and Section 2.2. Stop and ask the owner if any frozen choice departs from those rules, was set by hand, or relied on a locked window. |

Paths are relative to `final/factor-bl/` unless they start with `/`. If any number in Section 1 cannot be reproduced, stop and report before doing anything else.

### Terms used throughout

| Term | Meaning |
|---|---|
| Cell A (asset views) | Asset-level forecasts expressed as 30 asset views (P = I). |
| Cell B (factor views) | Factor-level forecasts expressed as K factor views. |
| Cell C, Cell D (cross cells) | Asset forecasts expressed as factor views (C); factor forecasts expressed as asset views (D). |
| Neutral control | The same cell with Q = PΠ, so the posterior equals the equilibrium, run with the live cell's Ω path. |
| VA | Value added: the live portfolio's net weekly return minus its neutral control's. |
| IR(VA) | Annualised information ratio of VA. |
| ΔIR(B−A) | IR(VA) of Cell B minus IR(VA) of Cell A. |
| κ, c | Transaction-cost hurdle, written as a multiple of the one-way cost c = 10 bp. |
| Stage II pipeline | The V2 "repairs": Ω set to forecast MSE without τ scaling, Q centred on PΠ, first factor dropped, hurdle κ. A slope-shrink step was also tried. |
| Placebo | Both forecast frames rolled by the same circular shift, then the full pipeline rerun. It keeps the forecasts' distribution and removes their timing. |

## 1. Evidence on hand before any new run

### 1.1 Results that stand

- The pre-registered M7 test (LSTM forecaster, `config/design_freeze.yaml`, evaluation 2010–2024) gave ΔIR(B−A) = +0.080 (95% CI −0.29 to +0.44, p = 0.67). That value sat at the 77th percentile of the time-shift placebo (placebo mean −0.067, 95th percentile +0.229), so H1 was not supported.
- Ridge forecasts show genuine skill on 2010–2024. The date-clustered Clark–West p-value is 0.004 for both asset and factor targets, and out-of-sample R² is +0.66% for assets and +1.04% for factors (`results/tables/pub_tab01*.csv`).
- The view structure shifts posterior effective degrees of freedom and turnover in the direction theory predicts.
- Clustering by date changes the forecast tests. On asset targets, pooled Clark–West standard errors are 2.1 to 3.8 times too small (column `se_inflation` in pub_tab01). Factor targets show a ratio close to 1.0.

### 1.2 V2 claims that do not stand

- The Stage II settings (the repairs, the hurdle κ, the horizon and the headline forecaster) were chosen after the 2010–2024 results had been seen.
- In the weekly headline (Ridge, κ = 0.25c), Cell B (factor views) has IR(VA) +0.487 and Cell A (asset views) −0.141, giving ΔIR +0.628. Cell B trades in 26 of 753 weeks. Of its +706 bps of 15-year value added, +661 bps (94%) come from April–June 2020, and without 2020 it earns +3.2 bps/yr.
- In the monthly headline (κ = 0), 70% of Cell B's value added comes from 2020. Without 2020, its IR(VA) falls from 0.42 to 0.18.
- The V2 tables contain 67 distinct ΔIR(B−A) specifications, of which 8 have p < 0.05 (6 positive, 2 negative). After a Holm adjustment only Chronos survives, and its Cell B still trails its own neutral control (IR(VA) −0.286).
- The Track 2 (LLM view) results come from the parser's uniform fallback.

### 1.3 Zero-skill placebo under the V2 repaired pipeline (run 2026-12-03)

The run used Ridge forecasts at weekly frequency with the Stage II flags (`scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25`) over 2010-01-04 to 2024-12-31. Each draw rolled both cached forecast frames (805 weeks, 2009-01-05 to 2024-12-24) by the same random shift of 26 to 779 weeks. It then reran the full pipeline, including Ω, against each cell's own neutral control. There were 40 draws with seed 7. Files: `v2_checks/placebo_s2.py`, `v2_checks/placebo_draws.csv`, `v2_checks/placebo_log.txt`.

| Statistic | Observed | Placebo mean (SD) | Placebo 95th percentile | Draws at or above observed | Empirical p |
|---|---|---|---|---|---|
| ΔIR(B−A) | +0.628 | +0.184 (0.324) | +0.655 | 4 of 40 | 0.12 |
| IR(VA), Cell B (factor views) | +0.487 | −0.354 (0.321) | +0.093 | 0 of 40 | 0.024 |
| IR(VA), Cell A (asset views) | −0.141 | −0.538 (0.224) | −0.124 | 3 of 40 | 0.098 |

The empirical p-value is (draws at or above observed + 1) / (N + 1).

The ΔIR headline sits at the 90th percentile of the placebo, so it fails the 95th-percentile rule of the original design. Zero-skill forecasts give factor views a head start of about +0.18 in ΔIR, while the V2 introduction asserts +0.50. Each cell's real forecasts beat their own shifted versions, and Cell B beat all 40. The Ridge forecasts therefore carry timing information within each structure, while the B-minus-A contrast does not clear the placebo. The per-cell result was found after the fact and rests mostly on 2020. It becomes a pre-registered secondary hypothesis (H1b) for the fresh windows and supports no claim from 2010–2024. Forty draws estimate the tail only roughly, so WP5 replaces them with a full enumeration of shifts. Both cells also lose value on average under zero skill, and WP8.2 must explain why before the placebo is relied on.

## 2. Reframing

### 2.1 Recommended reframing decisions

- R1 (one paper). Track 2 (LLM views) leaves this manuscript (decided, D1). The fixes listed under WP9 option B apply only if it is ever revived as a separate note.
- R2 (story order). The paper follows the order in which the evidence arrived. A pre-registered test returned a null (M7), a diagnosis located where forecast skill is lost between views and positions, and repairs count as exploratory until they pass on data no one has examined. This keeps the paper consistent with the M7 report and the recorded capstone presentation, both of which state that H1 was not supported.
- R3 (inference). As the supervisor asked, forecast-level tests (date-clustered Clark–West and Diebold–Mariano) carry the primary inference. ΔIR is an effect size that is always benchmarked against the zero-skill placebo and against a turnover-matched asset-view control. H2 stays exploratory.
- R4 (novelty). The τ-cancellation follows from the He–Litterman convention for Ω, and Idzorek (2007) and Walters (2014) discuss it. Centring views on the equilibrium is close to the active-management Black–Litterman model of Da Silva, Lee and Pornrojnangkool (2009). Averaging forecast errors by date before testing is standard practice (Driscoll and Kraay 1998; Gu, Kelly and Xiu 2020). The paper's contribution is measuring what these choices do to machine-learning views within a pre-registered design, and then testing them on fresh data.
- R5 (turnover hypothesis). One candidate contribution must be pre-registered before it is tested: views of lower dimension trade less, so they lose less when forecasts are noisy, which is the +0.18 zero-skill head start. The turnover-matched control in WP3.5 settles whether factor structure adds anything beyond the reduced trading.
- R6 (positive path). The positive result remains possible. If the pipeline frozen on 2000–2009 passes H1 and the turnover-matched control on the untouched 1965–1999 window, the paper can claim a validated improvement.
- R7 (venue). The venue follows the outcome (Section 2.3).
- R8 (analytical framing). Grinold's fundamental law with the Clarke, de Silva and Thorley (2002) transfer coefficient, IR ≈ TC × IC × √BR, gives the paper an analytical backbone. Factor views give up breadth (3 views against 30) in exchange for higher IC and lower turnover. The Ridge factor-target IC is 0.074 against an asset-target IC of 0.051. WP8.1 measures each term for each cell.

### 2.2 Pre-registered hypotheses for V3

Copy this subsection into `config/v3_freeze.yaml` word for word before any locked window is opened.

- H0-F (primary, forecast level). The frozen forecaster's asset and factor forecasts beat the benchmark forecast defined in the M4 design, as implemented in `src/evaluation.py`. The test is date-clustered Clark–West, one-sided, p < 0.05, run separately in each window. Diebold–Mariano statistics are tabulated as well.
- H1 (primary, portfolio level, decided on the BACKWARD window). Observed ΔIR(B−A) exceeds the 95th percentile of the full circular-shift placebo distribution.
- H1-C (required before claiming that factor structure matters). IR(VA) of Cell B minus IR(VA) of A* exceeds the 95th percentile of that contrast's own placebo distribution. A* is the turnover-matched asset-view control frozen in WP3.5.
- H1b (secondary). Each cell's IR(VA) exceeds the 95th percentile of that cell's own placebo distribution.
- H2 (exploratory). The cross cells C and D, as defined in the M4 design report.
- H3 (exploratory). The value added of factor views is concentrated in rebound periods after crashes (the mechanism in Daniel and Moskowitz 2016), with crash windows defined by the rule in WP8.3.

A positive H1 claim also requires robustness conditions, all declared in advance:

- ΔIR minus the placebo mean is positive in at least two of the three BACKWARD sub-periods (1965–1976, 1977–1988, 1989–1999).
- Dropping any single calendar year leaves ΔIR above the placebo median.
- ΔIR stays positive after the rule-defined crash windows are removed.

State the test's power in the paper. Scaling the 2010–2024 placebo SD (0.324 over 15 years) by √(15/T) puts the placebo SD for the 35-year BACKWARD window at about 0.21. Suppose the true ΔIR excess over the placebo mean equals the V2 estimate of +0.44. Then H1 passes with probability of about 0.67. If the true excess is half that, which the selection on 2010–2024 makes likely, the probability falls to about 0.27. A failed H1 is therefore weak evidence that no effect exists, and the paper must say so. The FORWARD window (21 months) has almost no power and carries no decision weight.

### 2.3 Outcomes and the paper each one produces

| Outcome | Condition | Paper | Realistic venues |
|---|---|---|---|
| α | H0-F, H1 and H1-C pass on BACKWARD, along with the robustness conditions. | Factor-level machine-learning views add value in Black–Litterman beyond trading less, validated on a pre-sample window. | Quantitative Finance or Journal of Banking & Finance become realistic. |
| β | H0-F and H1 pass while H1-C fails. | Factor views help because they trade less, which gives a turnover-control paper with practical guidance for noisy forecasts. | Journal of Portfolio Management, Journal of Asset Management. |
| γ | H1 fails. | A pre-registered null with a fundamental-law decomposition of where forecast skill is lost. It has two method results: date-clustered Clark–West, and a placebo-benchmarked ΔIR, which is needed because views of lower dimension mechanically trade less. | Finance Research Letters, Journal of Asset Management. |
| δ | H0-F fails on BACKWARD. | The forecaster has no skill in that era, so the BACKWARD window says nothing about how skill transmits into value. The paper reports this and uses outcome γ with that caveat. | As for γ. |

Working titles for each outcome:

- α: "Factor-level machine-learning views in Black–Litterman: evidence from a pre-registered design and a pre-sample test"
- β: "Fewer views, fewer trades: factor-level views as turnover control for noisy return forecasts"
- γ: "Forecast skill that does not pay: where Black–Litterman portfolios lose the value of machine-learning views"

### 2.4 Outside this plan

A different mechanism would be a new study with its own selection window and does not belong in this manuscript. One example is partial adjustment toward the Black–Litterman target at a chosen trading rate (Gârleanu and Pedersen 2013) in place of the hurdle.

## 3. Rules for the executing agent

1. Use the shared environment `/home/seqaeon/Downloads/venv` and never create another one. Install missing packages into it. `pip install arch` is needed, because `arch.bootstrap` provides StepM (Romano–Wolf), SPA (Hansen) and `optimal_block_length` (Politis–White).
2. Ask the owner before downloading any file larger than 100 MB. The Ken French files are a few MB. The Chronos-Bolt-Small weights are already cached (183 MB in `~/.cache/huggingface/hub`).
3. Commit under the owner's configured git identity after each work package. Never add an AI co-author trailer or AI attribution line to commits, pull requests or the paper.
4. The sample windows (enforced in code by WP2.1) are:
   - SELECTION, 2000-01-03 to 2009-12-31: open.
   - BACKWARD, 1965-01-04 to 1999-12-31: locked until the freeze is approved.
   - RETEST, 2010-01-04 to 2024-12-31: locked for every selection step. V2 already used this window, so every result on it is labelled a re-test.
   - FORWARD, 2025-01-02 to 2026-09-30: locked until the freeze is approved. Its data are already on disk, because `data/raw/*daily*.zip` runs to 2026-09-30. Do not load past 2024-12-31 before the freeze.
5. Returns inside a locked window may serve as training data for forecasts used in SELECTION; for example, the 1990s train the forecasts for the 2000s. No backtest, VA or placebo may be computed inside a locked window before the freeze.
6. No locked window may be used to choose the forecaster, κ, horizon, Ω scale, repair flags, cost model, crash list or sub-period boundaries.
7. Every backtest run goes into the specification registry (WP2.3), including failed runs and runs later traced to bugs. Nothing is deleted.
8. Once a locked window is opened, the freeze never changes. A bug found after that point is fixed and logged in `DEVIATIONS.md` with before and after numbers for every affected window, and both sets of results are kept.
9. TS-JEPA, which was pretrained on pre-2000 returns, and Chronos-Bolt, whose pretraining corpus is not documented, carry no weight in BACKWARD claims.
10. Every number in the manuscript comes from `report_pub/numbers.tex` (WP2.4). No result number is typed by hand.
11. Keep `OPEN_QUESTIONS.md` (unresolved items) and `DECISIONS.md` (one ADR-style entry per consequential decision) up to date.

## 4. Work packages

### WP0. Snapshot and repository hygiene

This package closes M5 (uncommitted code), part of S1b (where the freeze came from) and the false docstring.

1. Copy `results/tables/` to `results/v2_snapshot/tables/`. Record the md5 of `report_pub/manuscript_v2.pdf`, which is currently identical to `../Group17865_Publication_V2.pdf`.
2. On branch `publication-v2`, commit the current working tree as a single commit and tag it `v2-as-circulated`. The tree holds 9 modified files (6 in `src/`), about 30 untracked V2 files, `v2_checks/` and this plan. Then create branch `v3` from that tag.
3. In `DECISIONS.md`, record where each freeze file came from. `config/design_freeze.yaml` is the pre-registration from 30 October. `config/publication_freeze.yaml` was written at 20:09 on 2026-11-25, after the diagnostic tables of 18:55 that day. The second file is a record made after the fact and must never be described as a pre-registration.
4. Correct the `BacktestParams` docstring at `src/backtest.py:43`, which currently says the settings were frozen before the evaluation sample was opened.
5. Reproduce the weekly headline from cache with `python v2_checks/placebo_s2.py 0 /dev/null`. Expect Cell B IR(VA) +0.487, Cell A −0.141 and ΔIR +0.628. Then reproduce the monthly run with `v2_checks/monthly_years.py`.
6. Create the private remote repository as set out in D3 and push the branches and tag.

WP0 is done when the tag exists, the reproduction matches to three decimals, and the 39 existing tests pass.

### WP1. Code fixes

This package closes S2d (CI and p-value disagree), S6 (DSR), M5b (placebo branch), M5c (annualisation workaround) and S1d (table rows that mix κ values).

1. Bootstrap (`src/evaluation.py`, `bootstrap_delta_ir`, lines 169–170). The CI is taken from percentiles of the uncentred draws while the p-value comes from centred draws, so the two can disagree. For example, ΔIR +0.409 has p = 0.046 and a 95% CI of −0.07 to +0.73. Compute both from the same draws: use the percentile CI, and set p = 2 × min(share of draws ≤ 0, share of draws ≥ 0). Use the stationary bootstrap (Politis and Romano 1994) with 10,000 resamples. Take the average block length from `arch.bootstrap.optimal_block_length` (Politis and White 2004, with the Patton, Politis and White 2009 correction) and record it. Add a test on simulated series showing that p < 0.05 exactly when the 95% CI excludes zero.
2. Annualisation (`run_publication_v2.py:128`). The bootstrap hard-codes 252/5 periods per year, and the caller rescales the result by `scale_fix`. Make periods per year an explicit argument equal to 252/h and delete the rescale. Test with simulated series of known annualised IR at h = 5, 21 and 63.
3. Deflated Sharpe ratio (`run_publication_v2.py:105`, `eval_2x2(n_trials=24)`). DSR is currently applied to the absolute portfolio Sharpe ratio with a hard-coded trial count. Apply it to the Sharpe ratio of each cell's VA series. Set N to the number of trials in the relevant registry family, and take the cross-trial variance of Sharpe ratios from the registry (Bailey and López de Prado 2014). If the owner prefers, drop DSR and rely on WP7.
4. Placebo (`src/backtest.py`, `run_cell`, `shift_map` branch). This branch skips `center_on_pi`, so the repository's own placebo does not run the Stage II pipeline. Move the logic of `v2_checks/placebo_s2.py` into `src/placebo.py`:
   - Apply the same shift s to both forecast frames, then recompute everything downstream: Ω, slope shrink, centring and the hurdle.
   - Enumerate every admissible shift. The minimum shift is 26 periods for weekly data, 6 for monthly and 2 for quarterly.
   - Run the shifts in parallel with joblib.
   - For each draw, store gross and net VA, costs, mean turnover, trading weeks, IR(VA) per cell and every contrast.
   - Add tests showing that shift 0 reproduces the live run to within 1e-12 and that all cells receive the same shift.
5. Table builders (closes S1d). The TS-JEPA row of V2 Table 2 combines a Sharpe ratio at κ = 0.5c (0.858) with a ΔIR at κ = 0 (+0.531). Every table row must now take all of its columns from one spec_id in the registry. Add a test in which a table builder fails if a row draws on two spec_ids.

WP1 is done when the new tests and the 39 existing tests pass. Each number that changes against WP0.5 must have a documented reason.

### WP2. Infrastructure

1. Sample lock (`src/sample_lock.py`). This module holds the window table from Rule 4. Wrap `run_cell` so that it raises an error if the backtest range overlaps a locked window, unless all of the following hold:
   - `config/v3_freeze.yaml` exists and is committed.
   - Its sha256 matches `results/v3/FREEZE_SHA256`.

   Test both branches.
2. Data range.
   - Extend `DataStore` loading back to 1955-01-03 so that BACKWARD has ten years of training history. Extend it forward to 2026-09-30, but read those dates only after the freeze.
   - Before 1970, check the 30-industry daily file for missing-value codes (−99.99 or −999) and record how they are handled.
   - Check how `src/data_loader.py` builds market-cap weights in the early sample. Industry portfolios before July 1962 contain NYSE stocks only.
3. Training-window rule. Read the rule in `src/forecaster.py`, `src/modern_forecasters.py` and `run_publication_v2.py`. If forecasters train on a window that expands from SAMPLE_START, change every V3 window to a fixed rolling window equal to V2's first-fit length (about nine years). That way each window uses the same amount of history. Record the rule in the freeze.
4. Specification registry (`results/v3/spec_registry.csv`). Write one row per backtest with:
   - spec_id (a hash of all parameters) and the git commit;
   - window, forecaster, horizon, universe and K;
   - the four repair flags, κ multiplier, cost in bp, Ω multiplier and seed;
   - cell, and whether the run is live or a control;
   - IR(VA), VA in bps/yr, mean turnover and trading weeks;
   - the path to the stored VA series (`results/v3/va/<spec_id>.parquet`; pyarrow 18.1 is installed).
5. Numbers file. `make_numbers.py` reads the registry and result tables and writes `report_pub/numbers.tex`, with one `\newcommand` per reported number and the source spec_id in a comment. The manuscript uses only these macros for results.

### WP3. Selection on 2000–2009

This package closes S1a, S1c, S1e and S1g.

1. Forecasts for SELECTION. Use rolling quarterly refits and produce forecasts for every rebalance date from 2000-01-03 to 2009-12-31 at horizons of 5, 21 and 63 trading days.
   - Per D2, the core set is Ridge, LSTM, PatchTST/iTransformer-lite and System-One. LSTM was the pre-registered M7 primary; run 1 seed for a first pass and 3 seeds for the final.
   - Per D2, DF-BL, TS-JEPA and Chronos-Bolt also run as secondary forecasters. TS-JEPA's pre-2000 pretraining is clean for this window. Chronos-Bolt is exploratory only.
2. Choose the forecaster from SELECTION forecast metrics only. From the core set only, pick the one with the highest mean date-clustered Clark–West t-statistic across the asset and factor targets, and break ties toward the simpler model. This replaces V2's switch from the pre-registered LSTM to Ridge after the test results were known. Report every other forecaster as secondary.
3. Declare the pipeline grid in `config/v3_selection_grid.yaml` and commit it before the first selection run.
   - It turns each of the four repair flags (`scale_omega_by_tau`, `center_on_pi`, `drop_f1`, `slope_shrink`) on and off.
   - It sets the κ multiplier to 0, 0.25, 0.5 or 1, and the horizon to 5, 21 or 63 days.
   - That gives 192 configurations, which mirrors the space V2 searched.
   - Run Cells A, B, C and D, each against its own neutral control with the same Ω path.
4. Selection rule. Tune each cell separately, so that both view structures get the same tuning effort.
   - The horizon is shared by the cells. It is the one that maximises the mean of Cell A's and Cell B's best IR(VA).
   - Choose the flags and κ for each cell by the highest net IR(VA) against the neutral control.
   - Then apply the one-standard-error rule: among configurations within one bootstrap SE of the best, take the one with the lowest mean turnover.
5. Matched controls, derived in code on SELECTION and frozen as numbers.
   - A* (turnover-matched) comes from bisecting a multiplier m on Cell A's Ω until A's mean turnover equals Cell B's to within 2%. If m would have to exceed 10⁴, match on Cell A's hurdle κ instead and record which lever was used.
   - A_dof (DoF-matched) comes from bisecting m until A's mean posterior effective degrees of freedom, tr[(A+B)⁻¹B], equal Cell B's.
6. Run the placebo analysis of WP8.2 on SELECTION here, before the freeze, so that any artifact it reveals is fixed before a locked window is opened.
7. Report the selection-window results in full, labelled in-sample, with the concentration statistics from WP6.3.

Ridge forecasts take about 2 minutes per horizon and target. For one forecaster, the grid takes about 2 to 3 hours on one process, or 20 to 30 minutes with 8 workers.

### WP4. Freeze (D4: approved in advance, with conditions)

Write `config/v3_freeze.yaml` containing:

- the forecaster and its training-window rule, and the horizon;
- the flags and κ chosen for each cell;
- the Ω multipliers for A* and A_dof, and the lever used for A*;
- the cost model: 10 bp as primary, with 25 bp and 50 bp sensitivity runs for BACKWARD, because commissions were fixed before May 1975 and spreads were wider;
- the placebo design: full enumeration for H1 and H1-C on BACKWARD, and every second shift elsewhere;
- the bootstrap settings;
- the hypotheses and decision rules in Section 2.2;
- the sub-period boundaries, the crash-window rule (WP8.3) and the window table;
- the sha256 of each data file.

Commit the file, store its sha256 in `results/v3/FREEZE_SHA256`, and show the owner a short summary of the frozen choices. Under D4 the agent then continues to WP5, unless a frozen choice departs from the WP3 and Section 2.2 rules, in which case it stops and asks.

### WP5. Confirmatory runs

Open the windows in this order: BACKWARD, then FORWARD, then RETEST. One script, `run_v3_confirm.py --window <name>`, opens each window once and reads only the freeze file.

In each window, run:

- Forecasts with rolling refits. In BACKWARD, the first refit falls at the end of 1964 and trains on 1955–1964.
- Cells A, B, C, D, A* and A_dof, each with its neutral control.
- Placebo distributions for ΔIR(B−A), for IR(VA) of B minus IR(VA) of A*, and for each cell.
- Stationary-bootstrap CIs from WP1.1.
- Date-clustered Clark–West and Diebold–Mariano tests on the forecasts.
- Trading weeks and turnover, VA by year, ΔIR with each year left out in turn, and ΔIR without the crash windows.

`evaluate_decisions.py` reads the freeze and the outputs and prints PASS or FAIL for H0-F, H1, H1-C, H1b and each robustness condition. Neither the agent nor the owner overrides it. Quote its output unchanged in the paper.

One BACKWARD pair (about 1,826 weeks) takes about 80 s. Full enumeration means about 1,800 shifts, plus A* runs for H1-C, which comes to roughly 6 to 8 hours with 8 workers (an overnight run). The RETEST full enumeration (about 750 shifts at 33 s each) takes about 1 hour with 8 workers.

### WP6. Robustness and full disclosure

This package closes S2a–c and S4.

1. Under the frozen pipeline, rerun every variant V2 ran, on both RETEST and BACKWARD:
   - horizons of 5, 21 and 63 days;
   - universes of 30 industries, 49 industries and the 25 size and book-to-market portfolios;
   - economic factors (Fama–French five factors plus momentum) and K = 2, 3 and 4;
   - costs of 0, 5, 10, 20 and 30 bp, the κ grid, and slope shrink on and off.
2. Report every row in an appendix table built from the registry and in a specification-curve figure (Simonsohn, Simmons and Nelson 2020). Where relevant, the main text must also show the results that went against the V2 claims:
   - quarterly Ridge ΔIR −0.17 and −0.29;
   - quarterly System-One −0.63 (p = 0.005);
   - economic factors at κ = 0, −0.51 (p = 0.02);
   - monthly at κ = 0.25c, +0.11 (p = 0.66);
   - 49 industries, +0.14 (p = 0.55);
   - size and book-to-market portfolios, −0.30;
   - κ = c, where Cell B never trades, −0.12;
   - slope shrink, +0.097 (p = 0.77);
   - Cell B IR(VA) of −0.21 in 2010–2019 and −0.28 in 2020–2024;
   - Cell B IR(VA) of +0.022 at 5 bp.
3. For every headline number, report how concentrated it is:
   - the share of VA from the top 1% and top 5% of weeks;
   - trading weeks, total turnover and VA by year;
   - the result without 2020 (RETEST) and without the rule-defined crash windows.
4. Describe agreement across variants as a share, for example "9 of 14 variants". Do not use phrases such as "generalises cleanly".

### WP7. Multiplicity and the deflated Sharpe ratio

This package closes S1f and S6.

1. Rebuild the V2 specification family.
   - It holds the 67 unique ΔIR(B−A) specifications in `results/v2_snapshot/tables/`.
   - It also holds every run in `diagnostic_sweep.py`, `ablations.py`, `run_chronos_benchmark.py` and `run_publication_v2.py`. Enumerate their loops so that the trial count is complete.
   - Rerun each specification from the cached forecasts with its VA series saved. This uses the CPU only and takes about 40 minutes on one process.
2. Run Romano–Wolf stepdown (`arch.bootstrap.StepM`; Romano and Wolf 2005) and Hansen's SPA test (`arch.bootstrap.SPA`; Hansen 2005). Use one stationary-bootstrap index set shared by all specifications.
   - The per-period series is each specification's contribution to ΔIR, built from VA series standardised by their full-sample SD. This is an approximation, and the paper must say so.
   - Keep Holm as a conservative reference.
3. Report the V2 family (exploratory history) and the V3 confirmatory family (H1, H1-C and H1b on BACKWARD) separately.
4. Compute the DSR as described in WP1.3, with N taken from the registry.

### WP8. Diagnosis

1. Fundamental-law decomposition, for each cell and window. Measure:
   - forecast IC at the forecast's own level;
   - posterior IC, the cross-sectional correlation between the posterior tilt μ_BL − Π and realised asset returns, computed for every cell on the same 30 assets;
   - the transfer coefficient, the cross-sectional correlation between realised active weights (live minus control) and the unconstrained optimal active weights;
   - breadth, the effective number of views per rebalance times rebalances per year, adjusted for overlapping horizons;
   - predicted IR = TC × IC × √BR, set against realised gross and net IR(VA).

   The resulting table shows where each cell loses value: through breadth, through the long-only cap of 25%, or through costs.
2. Placebo analysis, run on SELECTION before the freeze. Explain why both cells lose value on average under zero skill; in the 2010–2024 draws, the mean IR(VA) was −0.54 for Cell A and −0.35 for Cell B.
   - Split each placebo IR(VA) into gross VA and costs.
   - Compare placebo turnover and trading weeks with the live run.
   - Check whether the Ω or slope estimates computed from shifted forecasts produce tilts with a systematic sign.

   Fix any artifact before WP4.
3. Crash windows (H3). A week falls in a crash window if the value-weighted market (Fama–French Mkt-RF plus RF) is at least 20% below its running 52-week high, and the window extends 26 weeks past the trough. Report VA per episode and per cell. There are few episodes, so this analysis stays descriptive.
4. Transmission chain. Write one row per cell, giving forecast IC, posterior IC, transfer coefficient, gross IR(VA) and net IR(VA) in sequence.

### WP9. Track 2 (LLM views)

This package closes S5a–f. The owner chose option A (D1).

Option A (chosen) is to cut Track 2 from this paper. Move its scripts to `track2/`, remove its claims from the abstract, results and conclusions, and list it as future work.

Option B (not chosen; kept for reference if the track is revived as a separate note) would require these fixes:

1. Truncation. `run_track2_live_openrouter.py:254` caps output at 160 tokens for two views and 1,100 for 30 assets. GPT-4o-mini averaged exactly 1,100 tokens and Gemini Flash-Lite 1,087.5, so the 30-asset JSON was cut off. Raise the cap to at least 4,096 tokens for 30 assets. Use the provider's JSON or structured-output mode where one exists, and log `finish_reason` for each call.
2. Defaults.
   - Line 256 initialises single-pass probabilities at 1/7, and `extract_json` returns `{}` on failure.
   - Monte Carlo predictions default to 0.0. That floors Ω at 1e-10 and forces DoF = K, which is where the 2.00 for gemini-4-hydrogen comes from.
   - Record each failure as missing and exclude it. Report truncation and parse-failure rates per model and arm.
   - Drop a date from the Monte Carlo arm if fewer than 4 of its 5 samples parse.
3. Look-ahead. The 30 evaluation dates are two per year in 2010–2024 (lines 179–185), which falls inside every model's training period. Anonymisation and the year-guessing check lower the risk, but they cannot rule out recall (Glasserman and Lin 2023; Sarkar and Vafa 2024; Lopez-Lira, Tang and Zhu 2025). Evaluate only weekly dates after the latest training cutoff of the models used. February 2025 to September 2026 gives about 85 dates. Keep the anonymisation.
4. Models. Replace `google/gemini-4-hydrogen` with pinned, documented model IDs, and store the model string the API returns.
5. Inference. Bootstrap CIs over dates for ECE, Brier score, IC and DoF. Make no ratio claim without a CI.
6. Budget. Each date needs about 13 calls per model: one single pass and five Monte Carlo samples for each of the two view types, plus the year-guessing check. At about 1,500 input and 1,500 output tokens per call, 85 dates cost on the order of $1–2 per small model at current list prices. Confirm the prices and set the hard cap with the owner.

### WP10. Manuscript

This package closes F1, M1–M4 and P1–P8.

Structure the paper as follows, adapted to the outcome in Section 2.3:

1. Introduction: the question, the pre-registered design and the result.
2. Related work.
3. Data, sample windows and the freeze.
4. Forecast-level results.
5. Portfolio results, with the placebo and the turnover-matched control.
6. Diagnosis: the fundamental-law table and concentration.
7. Robustness: the specification curve and the full appendix table.
8. Limitations.
9. Conclusion.
10. Declarations.

Make these specific corrections:

- M1a. The abstract says every cell "destroys 445 to 794 bps/yr". The 445 is Cell B's cost drag, the actual VA ranges from −755 to −794 bps/yr, and the conclusions give a third range, 367–582. Regenerate all three from `numbers.tex`.
- M1b. The Clark–West standard-error inflation is given as 3.1–4.3× in the introduction, 3.1–3.8× in the results and 2.1–3.8× in the tables. Use the table values for asset targets and state that factor targets show about 1.0×.
- M1c. The claim "IR(VA) from +0.205 to +0.487 at every cost level" is false, because IR(VA) is +0.022 at 5 bp.
- M1d. Replace the "+0.50 IR" head start with the placebo mean measured in WP5.
- M1e. The row labelled "Repairs 1–3 at 0 bps" also switches on slope shrink (`diagnostic_sweep.py:674`). Label every row by the flags it actually uses.
- M2. Rewrite the contribution paragraph as set out in R4.
- M3. Add a related-work section and a limitations section, and add the references in Appendix B.
  - Download each open-access paper into `literature/`.
  - Check every bibliographic entry against Crossref before citing it.
  - Fix the empty `pages` field in `Lin2025`.
- M4. Write one paper with about half the current number of tables.
  - Define every term at first use, or remove it: System-One, VA, IC, slope, the cost unit c in κ = 0.25c, and TSFM.
  - Replace the 36 code identifiers set in `\texttt` with notation or plain names.
- P1. Table 1 overflows by 106.5 pt, which cuts off the wall-clock column, and Table 2 overflows by 42 pt. Move wall-clock times to the appendix or use `tabularx`. No overfull box may exceed 1 pt.
- P2. `pdffonts` shows Type 3 fonts (F40, F41, F59–F76).
  - Load `\usepackage[T1]{fontenc}` with `\usepackage{lmodern}`, or install cm-super.
  - For any PDF figure, set `matplotlib.rcParams["pdf.fonttype"] = 42` in `make_publication_figures.py`.
  - Recheck with `pdffonts` until no Type 3 font remains.
- P3. The abstract currently has 401 words and 54 numbers. Bring it within the target journal's limit with no more than five numbers.
- P4. Name one journal in `\journal{}`. Quantitative Finance is published by Taylor & Francis, and `elsarticle` suits only Elsevier journals, such as Finance Research Letters and the Journal of Banking & Finance.
- P5. Remove the course and code leftovers: "M7" (8 occurrences), the "Stage I" and "Stage II" labels (11), the capstone group, and the git branch and hash in the author footnote. Move the freeze hash to the data and code availability statement.
- P6. Remove promotional wording: "decisive", "severe" (3 times), "explode", "generalize cleanly", "fails badly" and "Four sharp insights emerge".
- P7. Add the declarations Elsevier requires: competing interests, CRediT author contributions, data availability, and the declaration on generative AI use in writing. Agree the CRediT statement and the reframing with the co-author before submission.
- F1. State in the introduction that the repairs were developed after the pre-registered test and are evaluated on windows that no one had examined.

Follow the writing rules in `/home/seqaeon/.claude/CLAUDE.md`, section 5, and run its six-point checklist on each section. The rules include no "not X but Y" constructions, no counted signposts, units on every number, and a short descriptor beside every cell label.

### WP11. Final checks

The package is complete when all of the following hold:

- `pdffonts` lists no Type 3 font, the LaTeX log has no overfull box above 1 pt, and BibTeX reports no warnings.
- Every number in the PDF traces to a macro in `numbers.tex`, and every macro traces to a spec_id in the registry.
- All tests pass, `git status` is clean, and the registry row count matches the trial counts quoted in the paper.
- The output of `evaluate_decisions.py` appears unchanged in the results section.
- A search for the words listed under P6, and for "M7", "Stage I" and "Stage II", returns nothing.
- The abstract's word count is within the target journal's limit.

## 5. Issue map

Every issue from the assessment appears below. Items marked "added" were found while preparing this plan.

| ID | Issue | Evidence | Resolved by |
|---|---|---|---|
| S1a | The four repairs were designed after the null result on 2010–2024. | M7 tables; `diagnostic_sweep.py` | WP3, WP4, WP5 (BACKWARD), R2 |
| S1b | The freeze file was written after the diagnostic tables. | `config/publication_freeze.yaml` at 20:09, tables at 18:55 on 2026-11-25 | WP0.3, WP4 |
| S1c | κ was searched on test data, and Table 2 shows each model's best κ. | `tc_hurdle_grid` in the freeze; pub_tab02 | WP3, WP1.5 |
| S1d | The TS-JEPA row mixes κ values (Sharpe 0.858 at κ = 0.5c, ΔIR +0.531 at κ = 0). | pub_tab02 | WP1.5 |
| S1e | The weekly headline uses κ = 0.25c and the monthly uses κ = 0; monthly at 0.25c gives +0.11 (p = 0.66). | `run_publication_v2.py` | WP3.4 |
| S1f | Of 67 specifications, 8 have p < 0.05 and one survives Holm. | V2 tables | WP7 |
| S1g (added) | The headline forecaster switched from the pre-registered LSTM to Ridge after the test results were known. | `design_freeze.yaml`: `primary_forecaster: lstm` | WP3.2 |
| S2a | Cell B trades in 26 of 753 weeks; 94% of its VA comes from April–June 2020; it earns +3.2 bps/yr without 2020. | `v2_checks/trades_b.py` | WP5, WP6.3, WP8.3 |
| S2b | Sub-period results (−0.21 and −0.28) are not reported. | `results/tables/pub_tab05_robustness.csv` | WP6.2 |
| S2c | In the monthly run, 70% of VA comes from 2020, and IR(VA) is 0.18 without 2020. | `v2_checks/monthly_years.py` | WP6.3 |
| S2d | The ΔIRs called significant have CIs that include zero, and the p-value and CI come from different constructions. | `src/evaluation.py:169-170` | WP1.1 |
| S3a | ΔIR is positive for forecasters without skill: PatchTST +0.64, Chronos +1.03, TS-JEPA +0.70 under M7 settings. | V2 tables | WP3.5 (A*), WP5 (placebo), WP10 (skill column beside every ΔIR) |
| S3b | The paper acknowledges a head start yet tests against zero, and the pre-registered placebo was dropped. | manuscript introduction | WP1.4, WP5 |
| S3c (added) | The Stage II placebo puts the observed ΔIR at the 90th percentile (p = 0.12), with a head start of +0.18. | Section 1.3 | WP5, WP10 |
| S4 | Adverse results are omitted. | listed in WP6.2 | WP6 |
| S5a | The 30-asset LLM outputs were truncated, and the uniform fallback was scored as best calibrated. | `run_track2_live_openrouter.py:254, 256` | WP9 |
| S5b | gemini-4-hydrogen was capped at 160 tokens, and the Monte Carlo zeros give DoF 2.00. | `run_track2_add_gemini4.py` | WP9 |
| S5c | The ECE and DoF ratios compare models against default values (87× with hydrogen, while the paper says 28×). | Track 2 tables | WP9 |
| S5d | The LLM track uses only 15–30 dates and reports no CIs. | Track 2 scripts | WP9.5 |
| S5e (added) | The LLM evaluation dates fall inside the models' training periods. | `run_track2_live_openrouter.py:179-185` | WP9.3 |
| S5f | The model ID cannot be verified. | `run_track2_add_gemini4.py` | WP9.4 |
| S6 | DSR is applied to the absolute Sharpe ratio with N fixed at 24. | `run_publication_v2.py:105` | WP1.3, WP7.4 |
| M1a–e | Numbers are inconsistent across the paper. | items listed in WP10 | WP2.5, WP10 |
| M2 | Novelty is overstated. | not applicable | R4, WP10 |
| M3 | The paper has 19 references, no related-work or limitations section, and missing citations. | `report_pub/references.bib` | WP10, Appendix B |
| M4 | It packs three papers into nine pages and leaves terms undefined. | not applicable | R1, WP10 |
| M5 | The V2 code is uncommitted, the branch is identical to main, there is no remote, and a docstring is false. | `git status`; `src/backtest.py:43` | WP0 |
| M5b (added) | The repository's placebo branch skips centring. | `shift_map` branch in `src/backtest.py` | WP1.4 |
| M5c (added) | Annualisation relies on a rescaling workaround. | `run_publication_v2.py:128` | WP1.2 |
| P1–P8 | Presentation: overflowing tables, Type 3 fonts, abstract length, two journals named, course leftovers, promotional wording, missing declarations, BibTeX warning. | `report_pub/manuscript_v2.log`; `pdffonts` | WP10, WP11 |
| F1 | V2 reverses the M7 report and the recorded presentation. | not applicable | R2, WP10 |

## 6. Can this run on this PC?

Yes. Everything runs on this machine. The only work that needed an external service was the LLM track, which D1 cut.

The machine, checked on 2026-12-03, has:

- an NVIDIA RTX 3050 Ti Laptop GPU with 4 GB, with PyTorch 2.12 and CUDA 13.0 working;
- 16 CPU threads;
- 31 GB of RAM, of which about 10 GB were free at the time;
- 34 GB of free disk on /home.

| Task | Device | Time |
|---|---|---|
| Ridge forecasts, one window and horizon, both targets | CPU | about 2–4 min (pub_tab01: 93–114 s per target) |
| PatchTST/iTransformer-lite, System-One, DF-BL, TS-JEPA | GPU, chosen automatically by `src/modern_forecasters.py`, or CPU | 10–196 s per target and window (pub_tab01) |
| LSTM with 3 seeds, 15-year window (128 refits) | CPU by default (`src/forecaster.py:43`); GPU optional | at most 2.1 h on 2 cores (README); faster with 16 threads |
| LSTM with 3 seeds, BACKWARD (about 280 refits) | as above | at most about 4.6 h on 2 cores |
| Chronos-Bolt-Small inference | GPU | minutes; weights already cached |
| One weekly 2×2 backtest pair over 15 years | CPU | 33 s and 0.92 GB peak memory (measured) |
| Selection grid for one forecaster | CPU, 8 workers | about 20–30 min |
| Full placebo enumeration on RETEST | CPU, 8 workers | about 1 h |
| Full placebo for H1 and H1-C on BACKWARD | CPU, 8 workers | about 6–8 h (overnight) |
| Rerunning the V2 family for multiplicity | CPU, 1 process | about 40 min |

The GPU matters only for the neural forecasters. They are small (hidden size 64 or less) and fit easily in 4 GB. Backtests are the binding constraint, through CPU time and memory. At 0.92 GB per worker, 8 workers need about 7.5 GB, so either close large applications or use 6 workers.

If the LSTM moves to the GPU, use the same device in every window and set deterministic algorithms and seeds, because CPU and GPU runs do not produce bit-identical forecasts. Total machine time is roughly one to two days, mostly unattended, and no download exceeds 100 MB.

## 7. Prompt for the executing agent

> Read `final/factor-bl/V3_REVISION_PLAN.md` in full. Execute the work packages in order, starting with WP0, and obey Section 3 at all times. The owner decisions D1 to D4 in Section 0 are already made; apply them. After writing `config/v3_freeze.yaml`, show me a short summary and continue, but stop and ask if any frozen choice departs from the rules in WP3 and Section 2.2. Stop and ask me about any decision the plan does not cover. Commit after each work package with a short message and no AI attribution. After each package, report what changed, the numbers it produced, and anything that contradicts this plan. Record contradictions in `OPEN_QUESTIONS.md`, and continue to the next package only if the contradiction does not affect it.

## Appendix A. Evidence locations

- Sample constants: `run_publication_v2.py:52-53` (design sample 2000–2009, evaluation 2010–2024).
- DSR call: `run_publication_v2.py:105`. Bootstrap rescale: `run_publication_v2.py:128`.
- Centred bootstrap p-value: `src/evaluation.py:169-170`.
- False freeze docstring: `src/backtest.py:43`.
- Hurdle κ = 1.0 step, and the "6b_fixed_zero_cost" row with slope shrink switched on: `diagnostic_sweep.py:671-674`.
- Track 2 dates, token caps and defaults: `run_track2_live_openrouter.py:179-185, 254, 256`.
- Pre-registered design: `config/design_freeze.yaml` (primary forecaster LSTM, device CPU, design sample 2000–2009).
- Raw data coverage: the 30-industry and Fama–French daily files run from 1926-07-01 to 2026-09-30, and `FRED_DTB3.csv` runs to 2026-11-23.
- Forecast caches: `results/cache/` holds Ridge, System-One, PatchTST/iTransformer-lite, DF-BL, TS-JEPA and Chronos forecasts for 2009-01-05 to 2024-12-24. It holds no LSTM or GRU caches, so those forecasters must be retrained.

## Appendix B. References to add

Verify each entry against Crossref before citing it, and download the open-access versions into `literature/`.

- Black–Litterman:
  - Black and Litterman (1992, Financial Analysts Journal).
  - He and Litterman (1999, Goldman Sachs working paper).
  - Idzorek (2007, in Satchell, ed., Forecasting Expected Returns in the Financial Markets).
  - Walters (2014, SSRN 1314585).
  - Da Silva, Lee and Pornrojnangkool (2009, Journal of Portfolio Management).
  - Cheung (2013, Quantitative Finance, "The augmented Black–Litterman model"). This is the nearest prior work on factor-level views.
  - Kolm and Ritter (2017, European Journal of Operational Research).
- Active management:
  - Grinold (1989, Journal of Portfolio Management).
  - Clarke, de Silva and Thorley (2002, Financial Analysts Journal).
- Forecast evaluation:
  - Gu, Kelly and Xiu (2020, Review of Financial Studies).
  - Clark and West (2007, Journal of Econometrics).
  - Diebold and Mariano (1995, Journal of Business & Economic Statistics).
  - Driscoll and Kraay (1998, Review of Economics and Statistics).
- Bootstrap and multiple testing:
  - Politis and Romano (1994, JASA).
  - Politis and White (2004) and Patton, Politis and White (2009), both in Econometric Reviews.
  - Romano and Wolf (2005, Econometrica).
  - Hansen (2005, Journal of Business & Economic Statistics).
  - Bailey and López de Prado (2014, Journal of Portfolio Management).
  - Harvey, Liu and Zhu (2016, Review of Financial Studies).
  - Simonsohn, Simmons and Nelson (2020, Nature Human Behaviour).
- Sample design and mechanisms:
  - Linnainmaa and Roberts (2018, Review of Financial Studies), as precedent for pre-sample tests.
  - Daniel and Moskowitz (2016, Journal of Financial Economics).
  - Gârleanu and Pedersen (2013, Journal of Finance).
- Factors:
  - Fama and French (1993) and (2015), both in the Journal of Financial Economics.
  - Carhart (1997, Journal of Finance).
- Forecasters:
  - Nie et al. (2023, ICLR; PatchTST).
  - Liu et al. (2024, ICLR; iTransformer).
  - Assran et al. (2023, CVPR; I-JEPA), or the time-series JEPA source the code follows.
  - Ansari et al. (2024, TMLR; Chronos), plus the Chronos-Bolt release notes.
- Calibration (ECE):
  - Naeini, Cooper and Hauskrecht (2015, AAAI).
  - Guo et al. (2017, ICML).
- Track 2 only:
  - Glasserman and Lin (2023, arXiv 2309.17322).
  - Sarkar and Vafa (2024, SSRN).
  - Lopez-Lira, Tang and Zhu (2025, arXiv 2504.14765).

---

## WP12. Post-review exploratory diagnosis and Journal of Portfolio Management revision (added 2026-12-03)

All WP12 empirical runs are exploratory post-freeze analyses; `config/v3_freeze.yaml` (SHA-256 `06479df17f30...`) remains untouched, and every new backtest is logged to `results/v3/spec_registry.csv` + `results/v3/va/`. Target venue selected by the owner: **The Journal of Portfolio Management** (full-length ~4,500-word manuscript).

1. **Market-timing vs. cross-sectional ranking diagnosis (WP12.1):** Compute per-date cross-sectional asset IC across the 30 industries, per-factor $R^2$ (F1 market vs. F2 and F3 against zero and causal historical mean), and decompose realised portfolio VA into beta-timing vs. beta-neutral cross-sectional residual components. Rebuild Abstract, Section 6, and Conclusion around why fully invested portfolios cannot monetise common market-level shifts except through minor beta tilts.
2. **Fundamental-law breadth fix (WP12.2):** Define annualised breadth via independent views $\times 4$ ($K \times 4 = 12$ for factor views; average effective correlation rank $N_{\text{eff}} \times 4$ for asset views), and report posterior effective degrees of freedom separately as shrinkage intensity.
3. **Historical-mean forecast benchmark (WP12.3):** Retain the pre-registered zero benchmark and add causal expanding historical-mean $R^2$ and date-clustered Clark–West $p$-values (Welch and Goyal 2008; Campbell and Thompson 2008). Report Ridge's negative 2010–2024 asset $R^2$ explicitly and reword claims for negative-$R^2$ models.
4. **Matched-centring robustness (WP12.4):** Run matched-pipeline pairs on `BACKWARD` and `RETEST` where Cells A and B share identical centring (`both centered` and `both uncentered`), including circular-shift placebos for the matched-centered pair, and document the non-placebo-benchmarked tuning objective in Limitations.
5. **Ex-post turnover-matched control (WP12.5):** Bisect ex-post turnover-matched $A^*_{\text{ex-post}}$ separately on `BACKWARD` and `RETEST` (matching Cell B's realised turnover within 1.5%), evaluate via stationary bootstrap and circular-shift placebo, and qualify ex-ante $A^*$ vs. ex-post $A^*_{\text{ex-post}}$.
6. **JPM full-length manuscript & integrity/layout fixes (WP12.6):**
   - Reformat for *The Journal of Portfolio Management* (~4,500 words, Key Takeaways, Abstract, full sections, Appendix) with clean PDF metadata (`pdftitle`, `pdfauthor`), zero Type 3 fonts, zero overfull boxes, zero BibTeX warnings, `\clearpage` before Appendix, and non-overlapping Figure 2 ticks.
   - Replace inaccurate AI disclosure with an accurate, transparent statement reflecting AI agent assistance in coding, running experiments, generating tables/macros, and drafting text under human design, verification, and responsibility.
   - Apply all editorial fixes: remove "cryptographically froze" (note Zenodo snapshot at submission), replace raw verdict printout with a clean summary table, fix `16 flag combinations` arithmetic, recompute power using actual quarterly placebo SD (`0.185`), frame date-clustering as standard practice (Petersen 2009), remove hype words (`immutable`, `indispensable`, `proves essential`, `critical`, `cleanly`, `clean null`), confirm calendar-2020 definition of `−0.110`, expand Cheung (2013) & Kolm–Ritter (2021) discussion, and include corresponding-author contact cleanly.
