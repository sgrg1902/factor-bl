# Factor-Level Deep-Learning Views in the Black–Litterman Model

MScFE 690 Capstone, Group 17865 — Haastrup Jim and Shivanshu Garg.

Does it matter whether a deep-learning forecast enters Black–Litterman as one
absolute view per asset, or as a handful of views on factor portfolios? Almost
every study in this literature chooses the first and does not discuss it. This
repository runs the controlled comparison.

## The design in one table

Two networks see an identical 60-day window of the full industry
cross-section. One forecasts the N industries, the other forecasts the K
factor portfolios that clear the Marchenko–Pastur noise edge. Crossing the
forecast target with the view structure gives four cells:

|                    | Views on industries (`P = I`) | Views on factors (`P` = loadings) |
|--------------------|-------------------------------|-----------------------------------|
| **Asset network**  | **A** (baseline) `Q = r̂`      | **C** `Q = P r̂`                   |
| **Factor network** | **D** `Q = P⁺ ĝ`              | **B** (proposed) `Q = ĝ`          |

`B − A` is the comparison a practitioner faces. `C` and `D` are what turn it
into an experiment: holding the forecaster fixed and changing the structure
isolates the **structure effect**; holding the structure fixed and changing
the target isolates the **target effect**.

Every cell also runs a **neutral-view control** — same `P`, `Ω`, `τ`,
optimiser and costs, but `Q = P Π`, which leaves the posterior mean exactly at
the prior. Scoring each cell against its own control is necessary because a
design-sample placebo showed that with *zero-skill* forecasts the factor arm
still beats the asset arm by about +0.5 in information ratio, purely by
trading less. A raw Sharpe comparison would measure that, not the views.

## Getting the data

The pipeline reads six free files into `data/raw/`:

| File | Source |
|---|---|
| `30_Industry_Portfolios_daily_CSV.zip` | Kenneth R. French Data Library |
| `30_Industry_Portfolios_CSV.zip` | Kenneth R. French Data Library |
| `49_Industry_Portfolios_daily_CSV.zip` | Kenneth R. French Data Library |
| `49_Industry_Portfolios_CSV.zip` | Kenneth R. French Data Library |
| `F-F_Research_Data_Factors_daily_CSV.zip` | Kenneth R. French Data Library |
| `FRED_DTB3.csv` | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3` |

```bash
python fetch_data.py          # downloads all six, then checks every hash
python fetch_data.py --verify # check files you already have
```

Every file is SHA-256 hashed into `config/design_freeze.yaml`, so a reader can
confirm they have the same vintage. Both providers restate their files from
time to time; if a hash has moved, `fetch_data.py` says which file and that
the code will still run, rather than failing silently or pretending the
numbers will match to the last decimal.

## Running it

```bash
git clone https://github.com/<user>/factor-bl.git && cd factor-bl
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # or: conda env create -f environment.yml

python fetch_data.py                # raw inputs + hash check
python verify_data.py               # statistical fingerprint check
python -m pytest tests/ -q          # 32 tests, ~20 s
python run_all.py --stage design    # 2000-2009 only; writes the freeze file
python run_all.py --stage evaluate  # walk-forward 2010-2024
python ablations.py                 # 7 forecaster / K / universe configurations
python forecaster_portfolio.py      # portfolio comparison for each forecaster
python make_figures.py              # the seven report figures
python report/make_tables.py        # regenerate every LaTeX table
cd report && latexmk -pdf report.tex
```

`--stage evaluate` refuses to start until `config/design_freeze.yaml` exists,
and reloads the frozen settings rather than re-deriving them, so a
hyperparameter cannot quietly be re-chosen after the evaluation sample has
been seen.

**Runtime**, measured on two CPU cores at the real training-block size (2,456
samples of shape 60×30):

| | per refit | 128 refits (2 targets × 64 quarters) |
|---|---|---|
| LSTM, 3 seeds, 40-epoch cap | 59 s worst case | **2.1 h worst case** |
| LSTM, 1 seed, 40-epoch cap | 20 s worst case | 0.7 h worst case |
| ridge | 0.9 s | 2 min |

Those are ceilings: early stopping usually triggers well before the cap.
Forecasts are cached to `results/cache/`, so the backtest, the placebo and
every statistic rerun in minutes without retraining. Useful flags: `--seeds 1`
for a fast first pass, `--placebo-draws` to trade placebo precision for time,
and `--refresh` to ignore the cache.

## What the tests assert

The tests exist because the M5 peer review found a real mismatch between what
the report claimed and what the code did. Every structural claim the report
makes is asserted here rather than stated:

- `Q = P Π` leaves the posterior mean at the prior, for any `P` and `Ω` — and
  the posterior *covariance* still changes, which is why the control is needed.
- The He–Litterman identity `w* = (w_mkt + Pᵀ Λ)/(1+τ)`, to machine precision.
  This also corrects the M5 text: the property holds for portfolio **weights**,
  not for the posterior mean.
- Factor row 1 is **not** dollar-neutral while rows 2+ nearly are, settling a
  reviewer's question by measurement.
- Basis transfer is exact inside the factor subspace.
- Targets never leak into inputs; the embargo removes overlapping samples; and
  standardisation is fitted on the training split only — the specific leak the
  peer reviewers found in the M5 ridge benchmark.
- End to end on a synthetic market: informative views beat their own control
  and pure noise does not.

## Layout

```
config/design_freeze.yaml   frozen design, hyperparameters, raw-input hashes
src/data_loader.py          French and FRED parsing; point-in-time cap weights
src/factors.py              correlation PCA, Procrustes alignment, basis transfer
src/features.py             sequence windows, embargo, train-only standardisation
src/forecaster.py           LSTM, GRU, ridge and zero forecasters
src/views.py                the 2x2 cells, neutral controls, the Omega rule
src/black_litterman.py      posterior moments, equilibrium prior, optimiser
src/backtest.py             walk-forward training and portfolio simulation
src/evaluation.py           bootstrap, placebo, deflated Sharpe, CW and DM tests
tests/                      32 tests
fetch_data.py               download the six raw inputs, verify every hash
verify_data.py              independent statistical fingerprint check
run_all.py                  --stage design | evaluate | all
ablations.py                7 configurations: forecaster, K, universe
forecaster_portfolio.py     the portfolio comparison under each forecaster
make_figures.py             the seven report figures
report/                     LaTeX source; tables are generated, never typed
results/tables/             15 generated result tables (.csv and .md)
results/figures/            the seven figures, regenerated by make_figures.py
```

## What the study found

Four results, in the order the report makes them.

1. **The view structure does what the theory says.** Factor views move 1.50 of
   the thirty posterior degrees of freedom against 7.37 for asset views, and
   trade 0.73 per rebalance against 0.87. The mechanism is real and measurable
   (`fig06`).
2. **It does not pay.** ΔIR between the factor and asset arms is +0.080, with a
   95% bootstrap interval of [−0.299, +0.440] and an observed value at the 77th
   percentile of the time-shifted placebo — inside the distribution, not beyond
   it (`fig02`, `fig03`).
3. **The null is not an artefact of a weak forecaster.** Ridge — the linear
   control — is the strongest forecaster in the study, with positive
   out-of-sample R² on all four targets and a clustered Clark–West p of 0.004.
   It produces the most negative ΔIR of the three (`fig07`). The qualifier "at
   this signal level" is therefore not needed.
4. **The leak is the transmission, not the structure.** Every cell destroys
   value against its own neutral-view control, for every forecaster, including
   the one with detectable skill. Turnover rises with forecast strength — ridge
   trades 1.15 per rebalance against the LSTM's 0.87 — so Ω, transaction costs
   and the long-only cap, not the choice of `P`, are what the value leaks
   through.

A fifth result is about method rather than about markets. Scored on the same
industry target, the factor-trained forecaster beats the asset-trained one in
7 of 7 configurations on R², on the information coefficient and on the
attenuation slope (`fig05`). The configurations share data, so this is reported
as consistency of direction, not as a p-value.

## A correction to the M6 draft

The draft reported a Clark–West statistic of 5.29 (p = 6 × 10⁻⁸) for cell A.
That figure pooled 24,120 industry-date pairs as if they were independent. The
Clark–West term has an average pairwise cross-sectional correlation of 0.595
across the thirty industries, so pooling understates the standard error
badly. Clustering by date with a Newey–West correction gives t = 1.62
(p = 0.053) — an inflation factor of 3.75 (`fig04`).

The correction barely touches the factor targets (1.01× and 1.03×), because
factor portfolios are mutually orthogonal and pooling them was already nearly
valid. The view structure under study therefore also determines whether the
standard pooled test is correctly sized, which is a second-order argument for
factor-level analysis that no competitor paper makes.

`src/evaluation.py` now clusters by date and reports the invalid pooled
statistic alongside the corrected one, so the size of the correction stays
visible. Three unit tests pin the behaviour.

## A note on what this study can conclude

The power analysis is the binding constraint. Fifteen years of weekly
rebalances resolve a difference in information ratio of roughly 0.7 to 1.0,
which is larger than any effect worth expecting: the portfolio test would need
an effect 6.6× the one observed to reach 80% power, against 2.2× for the
forecast test. The forecast-level tests (Clark–West, Diebold–Mariano)
therefore carry the primary statistical weight, the portfolio difference is
reported as an effect size with a bootstrap interval and a placebo percentile,
and an interval containing zero is reported as uninformative rather than as
evidence of no effect.
