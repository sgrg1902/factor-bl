# M7 evidence pack — findings

Work done in response to Ivan's M6 feedback:

> *"The main limitation is statistical power at the portfolio level, so the
> forecast-level tests should carry the conclusions, and the market analysis
> is longer than it needs to be."*

I have changed nothing in the report. Everything below is new evidence and
suggested wording for you to fold in yourself. Tables referenced are in
`results/tables/`.

---

## 1. The M6 forecast-level inference was wrong, and it has to be fixed first

This is the most important item, because Ivan is asking those tests to carry
the conclusions and as published they cannot.

The M6 draft pooled every industry-date pair — 24,120 observations — and
treated them as independent when computing the Clark–West statistic. They are
not independent. The Clark–West term has an **average pairwise cross-sectional
correlation of 0.595** across the thirty industries, because industries move
together. Pooling therefore understates the standard error badly.

| Cell | t, pooled (M6) | p, pooled (M6) | t, clustered | p, clustered | inflation |
|---|---|---|---|---|---|
| A: asset fc on industries | 5.291 | 6 × 10⁻⁸ | 1.619 | 0.053 | 3.75× |
| D: factor fc on industries | 6.461 | 5 × 10⁻¹¹ | 1.655 | 0.049 | 4.30× |
| C: asset fc on factors | 1.498 | 0.067 | 1.706 | 0.044 | 1.01× |
| B: factor fc on factors | 1.413 | 0.079 | 1.523 | 0.064 | 1.03× |

The report's sentence *"the Clark–West statistic is 5.29 for cell A
(p = 6 × 10⁻⁸)… The networks have found something"* does not survive. The
corrected position is that all four sit at **p ≈ 0.04–0.06** — marginal
evidence of predictive content, not overwhelming evidence.

**There is an elegant detail worth putting in the paper.** The correction
barely touches the factor targets (1.01×, 1.03×) because factor portfolios are
mutually orthogonal, so pooling them was already nearly valid. It hits the
industry targets hard (3.75×, 4.30×) because industries are correlated. The
view structure you are studying therefore also determines whether the standard
pooled test is correctly sized — an unexpected second-order point in favour of
factor-level analysis, and one no competitor paper mentions.

Fixed in `src/evaluation.py`; three new unit tests pin it
(`test_clustered_clark_west_is_not_inflated_by_a_correlated_cross_section` and
companions). Table: `tab08_clustered_clarkwest.csv`.

---

## 2. Why the forecast-level tests deserve to carry the conclusions

Quantified rather than asserted (`tab12_power_comparison.csv`):

| Test | Observed | s.e. | t | Min detectable (80% power) | MDE ÷ observed |
|---|---|---|---|---|---|
| Portfolio ΔIR (B−A) | 0.080 | 0.189 | 0.42 | 0.529 | **6.6×** |
| Forecast A vs D loss diff | 6.53e-06 | 5.13e-06 | 1.27 | 1.44e-05 | **2.2×** |

Both are underpowered, but the portfolio test would need an effect **6.6×**
larger than the one observed, against **2.2×** for the forecast test. The
forecast-level test is three times closer to resolving its own effect. That is
the number to cite when you explain why the conclusions rest where they do.

---

## 3. The target effect is directionally universal across every configuration

Seven configurations: LSTM, GRU and ridge at K=3; LSTM at K=2, 4 and 5; and
the 49-industry universe at K=4. On the shared industry target, the
factor-trained forecaster (D) beats the asset-trained one (A) in **7 of 7** on
out-of-sample R², **7 of 7** on information coefficient, and **7 of 7** on the
attenuation slope (`tab13_target_effect_across_configs.csv`).

| Config | R² A | R² D | D − A | IC A | IC D |
|---|---|---|---|---|---|
| lstm K3 | −0.636 | −0.120 | +0.516 | 0.0019 | 0.0166 |
| lstm K2 | −0.636 | −0.149 | +0.487 | 0.0019 | 0.0204 |
| lstm K4 | −0.636 | −0.141 | +0.495 | 0.0019 | 0.0158 |
| lstm K5 | −0.636 | +0.106 | +0.742 | 0.0019 | 0.0215 |
| gru K3 | −0.118 | +0.151 | +0.269 | 0.0307 | 0.0387 |
| ridge K3 | +0.544 | +0.678 | +0.134 | 0.0381 | 0.0431 |
| lstm 49 ind, K4 | −0.544 | −0.077 | +0.468 | 0.0018 | 0.0111 |

**Be careful how you phrase this.** The naive sign test gives p = 0.016, but
the seven configurations share data and overlapping models, so they are not
independent draws. Report it as *consistency of direction*, not as a p-value.
The individual Diebold–Mariano tests remain insignificant in six of seven
(`tab11_ablation_dm.csv`); only K=5 reaches p = 0.050 and the 49-industry run
p = 0.072. So: the direction is robust, the magnitude is not resolvable.

---

## 4. The finding that changes the paper's conclusion

**Ridge beats both deep networks, on every measure.**

| Model (K=3) | R² A (%) | R² D (%) | R² C (%) | R² B (%) | CW t | CW p | slope range |
|---|---|---|---|---|---|---|---|
| LSTM | −0.64% | −0.12% | −0.68% | −0.52% | 1.4–1.7 | 0.04–0.06 | 0.02–0.27 |
| GRU | −0.12% | +0.15% | +0.10% | −0.25% | 1.6–2.3 | 0.01–0.05 | 0.26–0.40 |
| **Ridge** | **+0.54%** | **+0.68%** | **+0.88%** | **+0.91%** | **2.63–2.66** | **0.004** | **0.52–0.79** |

Ridge achieves a *positive* out-of-sample R² on all four targets, a clustered
Clark–West p of 0.004, and attenuation slopes three to thirty times closer to
one. The linear benchmark you included as a control is the best forecaster in
the study.

This matters because M6 attributed the null to weak forecasts — "the view
structure is not the binding constraint **at this signal level**". That
qualifier was doing a lot of work, and it was resting on the worst of the
three forecasters.

**So I re-ran the full portfolio comparison with each forecaster**
(`tab14_portfolio_by_forecaster.csv`, `tab15_headline_by_forecaster.csv`):

| Model | ΔIR (B−A) | 95% CI | p |
|---|---|---|---|
| LSTM | +0.080 | [−0.299, +0.440] | 0.66 |
| GRU | +0.284 | [−0.097, +0.654] | 0.14 |
| Ridge | −0.033 | [−0.371, +0.289] | 0.84 |

The null holds for all three, and the sign even flips. **The M6 conclusion is
therefore stronger than M6 claimed**: it is not conditional on a weak
forecaster. You can drop the "at this signal level" hedge, which is a rare
case of new evidence letting you say something *less* qualified.

---

## 5. The genuinely new result for M7

Look at the value added column with ridge forecasts:

| Model | Cell A | Cell B | Cell C | Cell D | Control Sharpe |
|---|---|---|---|---|---|
| LSTM | −1.038 | −0.957 | −1.155 | −1.019 | 0.84 |
| GRU | −1.056 | −0.773 | −0.941 | −0.933 | 0.84 |
| Ridge | −0.871 | −0.904 | −0.907 | −0.969 | 0.84 |

**Every cell destroys value for every forecaster — including the one with
positive out-of-sample R² and p = 0.004.** Net Sharpe does improve with ridge
(0.35–0.40 against 0.18–0.29 for LSTM), but the neutral controls sit at 0.84
regardless, so the views remain a net negative.

That is a sharper and more interesting claim than M6's. It is not "the
forecasts were too weak". A forecaster with genuine, statistically detectable,
positive-R² skill still loses money through this pipeline, because turnover
rises with forecast strength — ridge trades 1.15 per rebalance against LSTM's
0.87. **The binding constraint is the transmission from view to position:
Ω, costs and the long-only constraint, not the view structure and not raw
forecast accuracy.**

That reframes the contribution. You are no longer reporting a null; you are
reporting *where* the value leaks, with three forecasters spanning a wide
quality range all leaking in the same place.

---

## 6. Suggested next step for M7

The obvious experiment, now cheap because forecasts are cached: vary the
transmission rather than the views. Sweep the cost assumption to find the
break-even, relax the long-only cap, and scale Ω up and down. If value added
turns positive at zero cost, you have isolated the leak precisely and the
paper has a constructive conclusion rather than a null one. I estimate under
an hour of compute. Say the word.

---

## 7. Market analysis

See `market_analysis_short.md` — two drafts, 168 words and 96 words, against
your current 384, in your voice. The one line worth keeping whatever you cut
is the doubling of tracking error and tripling of turnover, because it is a
measurement from your own pipeline rather than an industry statistic.

---

## 8. Housekeeping

- `src/evaluation.py`: Clark–West now clusters by date with a Newey–West
  correction; the invalid pooled statistic is reported alongside so the size
  of the correction stays visible.
- The stationary bootstrap is vectorised — 5,000 resamples now take 0.30s
  instead of several minutes. It reproduces the M6 figures within Monte Carlo
  error (ΔIR +0.0802 identical; CI [−0.299, +0.440] against [−0.290, +0.442]).
- Test suite is at 32 passing.
- New scripts: `ablations.py`, `forecaster_portfolio.py`.
