# Rank, Don't Time: Which Forecast Skill Pays in Black-Litterman Portfolios

Replication repository for **"Rank, Don't Time: Which Forecast Skill Pays in Black-Litterman Portfolios"** by Shivanshu Garg and Pearse Jim.

## Overview

This repository contains the full backtest engine, forecasters, software sample-lock enforcement, frozen pre-registration specifications, unit tests, and logged empirical outputs (`results/v3/`) for our study comparing asset-level and factor-level Black-Litterman views across four disjoint historical windows (1965-2026).

Key findings reproduced by this package:

1. **Frozen quarterly ridge forecasts (1965-1999 confirmatory window):** Out-of-sample forecasts beat both zero and causal expanding historical-average benchmarks in date-clustered Clark-West tests ($p = 0.0191$ for 30 industries, $p = 0.0190$ for 3 PCA factors), yet factor views fail to outperform asset views ($\Delta\mathrm{IR} = -0.008$, 28.5th circular-shift placebo percentile).
2. **Market timing versus cross-sectional ranking:** Ridge's 1965-1999 accuracy sits exclusively in Factor 1 (aggregate market timing, out-of-sample $R^2 = +5.2\%$ against the historical average), while its cross-sectional IC across 30 industries is $+0.0043$ ($t = +0.19$). Because fully invested long-only Black-Litterman portfolios are invariant to uniform shifts in expected returns, market-timing skill reaches weights only through small active beta tilts.
3. **Timing sleeve and cross-sectional positive control:** Routing the frozen market forecasts to a separate stock and T-bill timing sleeve adds up to $+259.8$ bps/yr in certainty-equivalent return over 1965-1999 (Holm-adjusted $p = 0.088$). Feeding a monthly lasso with cross-sectional ranking skill ($\text{IC}_{\text{CS}} = +0.049$, $t = +3.85$) through the unchanged Black-Litterman pipeline yields statistically significant value added under both asset views ($\mathrm{IR} = +0.421$) and factor views ($\mathrm{IR} = +0.386$), with no detectable difference between view structures ($\Delta\mathrm{IR} = -0.035$).

## Pre-Registration and Sample Lock

* **Primary freeze (`config/v3_freeze.yaml`):** Committed at `81a3626` prior to opening the 1965-1999 confirmatory window. SHA-256 digest recorded in `results/v3/FREEZE_SHA256`:
  ```
  06479df17f30570c0bc4bd4fd22f632e0d43991adc9a55f3105928c58100ba38
  ```
* **Exploratory timing-sleeve and positive-control pre-registration (`WP13_PREREGISTRATION.md`):** Recorded prior to execution in commits `f249d14` and `fc7a0e1`.
* **Protocol deviations:** Documented in `DEVIATIONS.md`.
* **Full specification registry:** `results/v3/spec_registry.csv` (`1,002` logged runs across `914` unique specifications).

## Repository Layout

```text
config/                  Pre-registered freeze and selection grid YAML files
src/                     Black-Litterman engine, PCA/economic factors, forecasters,
                         backtest loop, circular-shift placebos, bootstrap/DSR, sample lock
tests/                   47 unit and integration tests
results/v3/              Frozen SHA-256, spec registry, confirmatory/robustness/WP12/WP13 outputs
results/v2_snapshot/     Archived exploratory V2 tables used in multiple-testing controls
WP13_PREREGISTRATION.md  Pre-registration protocol for timing sleeve and positive controls
DEVIATIONS.md            Logged early-sample data alignment deviations
```

## Quick Start and Reproduction

### 1. Environment and Unit Tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

All 47 unit tests verify the Black-Litterman posterior identities, Procrustes factor alignment, neutral controls, circular-shift placebos, bootstrap consistency, sample lock, and registry integrity without requiring network access.

### 2. Fetch Public Market Data

All equity return series come from Kenneth R. French's Data Library and the three-month Treasury bill rate comes from FRED (`DTB3`):

```bash
python fetch_data.py
python verify_data.py
```

### 3. Reproduce Confirmatory, Diagnostic, and Exploratory Pipelines

```bash
# 1. Selection window (2000-2009) and freeze verification
python run_v3_selection.py
python freeze_v3.py --verify

# 2. Confirmatory (1965-1999), forward (2025-2026), and re-test (2010-2024) windows
python run_v3_confirm.py
python evaluate_decisions.py

# 3. Robustness sweep (38 variants) and multiple-testing controls
python run_v3_robustness.py
python run_v3_multiplicity.py

# 4. Ranking/beta-timing decomposition, matched centring, and ex-post controls
python run_v3_wp12.py

# 5. Exploratory stock/T-bill timing sleeve and cross-sectional positive controls
python run_wp13.py
```

## License

MIT License (see `LICENSE`).
