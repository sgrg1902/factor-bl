# Checks run on the V2 manuscript (2026-12-03)

These scripts reproduce the V2 headline numbers from the cached forecasts in
`results/cache/` and test them. They import the repository code through an
absolute path (`REPO` at the top of each file).

| File | What it does |
|---|---|
| `placebo_s2.py N OUT.csv` | Reproduces the weekly Ridge Stage II result (kappa = 0.25c), prints live and control turnover and costs, then runs N zero-skill draws that roll both forecast frames by the same random shift and rerun the full pipeline. `N = 0` only reproduces the headline. |
| `placebo_draws.csv`, `placebo_log.txt` | Output of the 40-draw run (seed 7). Observed dIR(B-A) +0.628 sits at the 90th percentile (empirical p = 0.12). |
| `trades_b.py` | Profiles Cell B's weekly trades: trading weeks, turnover, value added by year, active share. |
| `monthly_years.py` | Value added by year for the monthly run (h = 21, kappa = 0), including IR without 2020. |

One weekly 2x2 pair over 2010-2024 takes about 33 s and peaks at 0.92 GB of memory.
