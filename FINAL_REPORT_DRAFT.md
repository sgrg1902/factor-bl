# Factor-Level Deep-Learning Views in the Black–Litterman Model

**MScFE 690 Capstone · Group 17865**
Haastrup Jim · Shivanshu Garg
Supervisor: Ivan Rudenko · 12 November 2026

> **Note to Shivanshu.** This is the condensed final report — the draft M7
> report is ~9,500 words, and the final submission asks for 10–12 pages
> (~3,500 words plus figures). Everything below is new wording drafted to that
> length, so reword it in your own voice as before. Where a paragraph is a
> straight compression of something you already worded, I have kept your
> phrasing where it still fits. Section 1.2 (pain points), section 7
> (applications and follow-up) and section 8 (conclusions) are entirely new —
> the rubric names them and the draft does not have them.
>
> Housekeeping still outstanding and fixed in this draft: the missing Δ in the
> H2 line, the `<github-url>` placeholder, and the two citations (ETFGI 2026,
> Sabban 2024) that are no longer referenced anywhere in the text.

---

## Abstract

Black–Litterman lets an investor state views on any portfolio, yet nearly every
study that generates views with machine learning states one view per asset and
does not explain the choice. We test it. Two neural networks see an identical
60-day window of the full cross-section of thirty US industry portfolios; one
forecasts the thirty industries, the other forecasts the three principal
components that clear the Marchenko–Pastur noise edge. Crossing the forecast
target with the view structure gives four portfolios, each scored against its
own neutral-view control. Over 753 weekly rebalances from 2010 to 2024, the
factor structure behaves exactly as the theory predicts — it moves 1.50 of
thirty posterior degrees of freedom against 7.37, and trades 16% less — but the
performance difference is +0.080 in information ratio with a bootstrap interval
of [−0.290, +0.442], at the 77th percentile of a time-shifted placebo. The null
survives three forecasters spanning a wide quality range, including a ridge
benchmark with positive out-of-sample R² and a date-clustered Clark–West p of
0.004. Every cell destroys value against its own control, and turnover rises
with forecast strength. The binding constraint is the transmission from view to
position, not the structure of the view.

**Keywords:** Black–Litterman, factor portfolios, deep learning, LSTM,
portfolio construction, transaction costs.

---

## 1. Introduction

### 1.1 The problem

Black and Litterman (1992) solved a practical failure of mean–variance
optimisation: fed sample means, the optimiser treats estimation error as
information and produces concentrated, unstable portfolios. Their remedy was to
start from the market's own implied returns and let the investor tilt away from
them only where the investor has a view, with the size of the tilt governed by
the stated confidence.

The model's most flexible feature is the **pick matrix** P. A view need not be
about a single asset. Each row of P is a portfolio, and the view attaches to
that portfolio's return. The original paper's worked examples are relative
views on pairs of currencies, and He and Litterman (1999) show that the
posterior portfolio is the market portfolio plus a weighted sum of exactly the
view portfolios — the rows of P are the only directions in which the investor's
opinion can move the portfolio at all.

That feature is almost never used in the machine-learning literature. The
standard construction sets P = I: one absolute view per asset, Q the vector of
predicted returns. With thirty assets the investor is asserting thirty
independent opinions, each estimated from a noisy and short history. The
alternative is to state a handful of views on factor portfolios, where each
view is estimated from the whole cross-section and the portfolio can move in
only a few directions.

Both choices are defensible, and neither is tested against the other in a
controlled way. That is the gap this project fills.

### 1.2 What goes wrong in current practice

Six weaknesses in the current literature motivated the design, and the study
ran into all six.

**Estimation error is amplified, not reduced, by the optimiser.** This is
Michaud's (1989) "error maximisation": the assets with the most overstated
means receive the largest weights. Black–Litterman dampens it but does not
remove it, and a view structure with thirty free directions gives the error
thirty ways in.

**Forecast accuracy is reported; what happens after the optimiser sees the
forecast is not.** Papers typically show an out-of-sample R² or a directional
hit rate, then a Sharpe ratio, with no account of the mechanism connecting
them. We found the two can move in opposite directions: our best forecaster
produces the worst portfolio.

**The view-confidence matrix Ω is set by convention rather than estimated.**
He and Litterman's proportional rule and Idzorek's (2007) confidence mapping
are conventions, not measurements. If Ω is wrong, the posterior weights are
wrong by construction, and no amount of forecasting skill repairs it.

**Improvements are reported without a control.** A factor-view portfolio trades
less than an asset-view portfolio whatever the signal. In our own design-sample
test, a factor arm fed *pure noise* beat an asset arm fed pure noise by about
+0.5 in information ratio, purely through lower turnover. A raw comparison
measures that, not skill.

**Cross-sectional inference is routinely mis-sized.** Pooling industry-date
pairs as independent observations is standard and wrong whenever the assets are
correlated. Our own M6 draft did it, and the correction moved a t-statistic
from 5.29 to 1.62 (section 5.4).

**Turnover and costs are treated as an implementation detail.** They are the
result. Every cell in this study loses to its own control, and the loss tracks
turnover.

### 1.3 Research question and hypotheses

> Does expressing deep-learning return forecasts as views on a small set of
> factor portfolios produce better risk-adjusted performance in a
> Black–Litterman portfolio than expressing the same information as one view
> per asset?

- **H1.** Factor-level views (cell B) deliver a higher information ratio of
  value added than asset-level views (cell A). Test: ΔIR(B − A) > 0, paired
  stationary bootstrap, and the observed value above the 95th percentile of the
  time-shifted placebo.
- **H2.** The advantage comes from lower effective dimensionality and lower
  turnover, not from a higher gross signal. Test: cell B shows lower effective
  degrees of freedom and lower turnover than cell A, and ΔIR(B − A) remains
  positive net of costs.
- **H3.** The effect decomposes into a *structure* effect and a *target*
  effect, separable by cells C and D.

---

## 2. Where this sits in the literature

Views on portfolios are not new. Cheung (2013) builds factor-based views
analytically; Kolm and Ritter (2021) give the general portfolio-view treatment;
Yuan (2025) applies factor views in a multi-asset setting. Nor is machine
learning new to Black–Litterman: Manish and Chahal (2026) generate deep-learning
views from technical and sentiment data, Lee et al. (2025) use a large language
model, and Lin et al. (2025) embed the model in a latent-variable Bayesian
framework. Zhao (2023) is closest to us — an LSTM trained on factor ETFs — but
compares against a market benchmark rather than against an asset-view arm built
from the same forecaster.

So the gap is narrow and specific. The two ingredients exist separately and
have been combined once; what does not exist is the controlled head-to-head
with the forecaster held fixed, a neutral-view control in every cell, and a
placebo that establishes what the comparison looks like with no signal at all.
That is the contribution, and its value does not depend on the sign of the
answer.

---

## 3. Data

Thirty value-weighted Fama–French industry portfolios, daily, from the Kenneth
R. French Data Library (French, 2026), with the forty-nine-industry set used for robustness.
Risk-free rates are the three-month Treasury bill (FRED series DTB3; Board of Governors, 2026). Sample:
3 January 2000 to 31 December 2024, split into a design sample (2000–2009, used
to choose every hyperparameter) and an evaluation sample (2010–2024, 753 weekly
rebalances). The split is enforced in code: the evaluation stage refuses to run
until a frozen design file exists and then reloads it rather than re-deriving
anything.

Market weights are reconstructed point-in-time from each industry's own return
history and the published market factor. The constructed weights correlate
0.9997 with the published market series at a tracking error of 0.52% per annum,
which is the accuracy limit of the reconstruction and is reported rather than
assumed away. Every raw file is SHA-256 hashed into the frozen design file, so
a reader can confirm the vintage.

---

## 4. Methodology

### 4.1 The 2×2 design

Two networks see an identical 60-day window of all thirty industry returns and
differ only in what they are asked to predict. Crossing the forecast target
with the view structure gives four cells:

|                     | Views on industries (P = I) | Views on factors (P = loadings) |
|---------------------|-----------------------------|---------------------------------|
| **Asset network**   | **A** (baseline), Q = r̂     | **C**, Q = P r̂                  |
| **Factor network**  | **D**, Q = P⁺ ĝ             | **B** (proposed), Q = ĝ         |

B − A is the comparison a practitioner faces. C and D turn it into an
experiment: holding the forecaster fixed and changing the structure isolates
the structure effect; holding the structure fixed and changing the target
isolates the target effect.

### 4.2 Factor portfolios

The number of factors is determined, not chosen. We take the eigenvalues of the
*correlation* matrix of design-sample returns and keep the components above the
Marchenko–Pastur edge (Marčenko and Pastur, 1967), (1 + √(N/T))², the largest
eigenvalue a pure-noise matrix
of the same shape would produce. Three components clear it for thirty
industries and four for forty-nine (**Figure 1**).

<<FIGURE 1>>

Loadings are re-estimated each quarter on a trailing 504-day window and aligned
to the previous quarter by orthogonal Procrustes rotation (Schönemann, 1966), with factor 1
sign-anchored to the market direction. Alignment is near-perfect: median
absolute cosine of 0.9997, 0.9939 and 0.9938 for factors 1 to 3, with no
quarter below 0.9. Each row of P is scaled to unit L1 norm so view magnitudes
are comparable across cells. Measured net exposures are 1.00, 0.29 and −0.14:
factor 1 is a long-only market proxy, factors 2 and 3 are near dollar-neutral
spreads. This was a reviewer's question, and it is settled by measurement
rather than assertion.

### 4.3 Forecasters

The primary forecaster is an LSTM (Hochreiter and Schmidhuber, 1997; hidden 64,
dropout 0.2, Huber loss,
early stopping, three seeds averaged), refitted quarterly on an expanding
window. A GRU (Cho et al., 2014) and a ridge regression run as benchmarks. Standardisation is
fitted on the training split only, and a five-day embargo removes samples whose
target window overlaps the validation split — this is the specific leak our M5
peer reviewers found in the earlier ridge benchmark, and it is now asserted by
a unit test.

Ω is estimated rather than assumed: the rolling 52-week mean squared error of
the realised view surprise, with a 26-week minimum, rebased when the factor
basis changes.

### 4.4 Neutral-view controls

Each cell is run a second time with Q = PΠ, which leaves the posterior mean
exactly at the prior for any P and Ω — but not the posterior covariance, which
still depends on both. Everything else is identical. Each cell is then scored
against its own control. Given the noise result quoted in section 1.2, this is
not a refinement; without it the headline would be an artefact.

### 4.5 Backtest and evaluation

Weekly rebalancing, five-day horizon, long-only with a 25% position cap, 10
basis points per side, λ = 2.5, τ = 0.05, EWMA covariance (span 180, window
756). The headline statistic is the information ratio of value added. Inference
is a paired stationary bootstrap (Politis and Romano, 1994; 5,000 resamples, identical index path for
both arms) and a time-shift placebo of 200 draws that replaces the view
surprise Q − PΠ at week t with the surprise from week t − s, destroying
forecast timing while preserving dispersion and cross-sectional shape.

Forecast-level tests carry the primary statistical weight, because the
portfolio test is underpowered by construction: to reach 80% power it would
need an effect 6.6× the one observed, against 2.2× for the forecast test
(section 5.5). All decision rules were fixed on the design sample before the
evaluation sample was run.

---

## 5. Results

### 5.1 The mechanism works

**Figure 1** shows that K = 3 is determined by the data. **Figure 6** shows what
that buys. Factor views control 1.50 of thirty posterior degrees of freedom
against 7.37 for asset views — a factor of five — and trade 0.73 per rebalance
against 0.87, a 16% reduction. H2's mechanism claim is confirmed exactly as
stated.

<<FIGURE 6>>

### 5.2 It does not pay

Net Sharpe ratios are 0.202 (A), 0.200 (B), 0.194 (C) and 0.250 (D). The
neutral-view controls sit at 0.843 to 0.846. Every cell therefore destroys
value: information ratios of value added run from −0.96 to −1.16
(**Figure 2**).

<<FIGURE 2>>

The headline is ΔIR(B − A) = **+0.080**, with a 95% bootstrap interval of
[−0.290, +0.442] and p = 0.669. The time-shift placebo places it at the 77th
percentile of its own null distribution, against a pre-registered threshold of
the 95th (**Figure 3**). **H1 is not supported.** The decomposition is equally
flat: structure effects of −0.118 (C − A) and +0.062 (B − D); target effects of
+0.018 (D − A) and +0.198 (B − C), the last with an interval of [−0.066,
+0.472]. Deflated Sharpe probabilities (Bailey and López de Prado,
2014), accounting for ten design-stage trials,
are 0.21 to 0.27 — none of the four portfolios survives its own trial count.

<<FIGURE 3>>

### 5.3 The null is not an artefact of a weak forecaster

The M6 draft hedged this result with "at this signal level", because the LSTM
has negative out-of-sample R² on every target. The hedge turns out to be
unnecessary, and the evidence against it is uncomfortable: **the ridge
benchmark is the best forecaster in the study.** It achieves positive
out-of-sample R² on all four targets (+0.54% to +0.91%), a date-clustered
Clark–West p (Clark and West, 2007) of 0.004, and attenuation slopes of 0.52 to 0.79 against the
LSTM's 0.02 to 0.27.

Re-running the full portfolio comparison under each forecaster gives ΔIR values
of +0.080 (LSTM), +0.284 (GRU) and −0.033 (ridge). Every interval contains
zero, and the sign flips (**Figure 7**). The null holds across a forecaster
quality range spanning 1.55 percentage points of out-of-sample R², so it is a statement about
the view structure, not about the LSTM.

<<FIGURE 7>>

### 5.4 A correction to our own inference

The M6 draft reported a Clark–West statistic of 5.29 (p = 6 × 10⁻⁸) for cell A
and concluded that the networks had found something. That figure pooled 24,120
industry-date pairs as independent. They are not: the Clark–West term has an
average pairwise cross-sectional correlation of 0.595 across the thirty
industries. Clustering by date with a Newey–West correction (Newey and West, 1987) gives
t = 1.62
(p = 0.053), an inflation factor of 3.75 (**Figure 4**). All four cells land at
p ≈ 0.04–0.06 — marginal evidence of predictive content, not overwhelming
evidence.

One detail is worth more than the correction itself. The adjustment barely
touches the factor targets (1.01× and 1.03×) because factor portfolios are
mutually orthogonal, so pooling them was already nearly valid. **The view
structure under study also determines whether the standard pooled test is
correctly sized** — a second-order argument for factor-level analysis that no
competitor paper makes.

<<FIGURE 4>>

### 5.5 Where the evidence is sharpest

Scored on the same industry target, the factor-trained forecaster beats the
asset-trained one in **7 of 7** configurations on out-of-sample R², on the
information coefficient and on the attenuation slope (**Figure 5**). The seven
configurations share data and overlapping models, so this is consistency of
direction, not a p-value; the individual Diebold–Mariano tests (Diebold and Mariano, 1995) remain
insignificant in six of seven. The direction is robust and the magnitude is not
resolvable, which is the honest summary.

<<FIGURE 5>>

### 5.6 What the results mean

The structure does what the theory says and it still does not pay, for any
forecaster. The reason is visible in the turnover column: ridge, the strongest
forecaster, trades 1.15 per rebalance against the LSTM's 0.87. Stronger
forecasts produce larger view surprises, larger surprises produce larger tilts,
and the tilts cost more than they earn once Ω, the long-only constraint and ten
basis points per side have had their say. **The binding constraint is the
transmission from view to position, not the structure of the view and not raw
forecast accuracy.**

---

## 6. Discussion and limitations

The design can establish the mechanism and can bound the performance effect. It
cannot resolve that effect: fifteen years of weekly rebalances detect a
difference of roughly 0.53 in information ratio at 80% power, and the observed
difference is 0.080. An interval containing zero is reported here as
uninformative, not as evidence of no effect.

Four limitations are material. One universe and one period: thirty US industry
portfolios from 2010 to 2024, a sample dominated by a long equity bull market.
One architecture family: LSTM, GRU and ridge, with no transformer and no
feature engineering beyond past returns. A fixed cost assumption of ten basis
points per side, applied uniformly, which is conservative for large-cap
industry baskets and lenient for anything less liquid. And the factor basis is
statistical rather than economic — principal components, not value, momentum or
quality, which carry their own literature and their own priced risk.

The most credible single improvement would be the transmission sweep described
next, because it tests the explanation this study arrived at rather than the
hypothesis it started with.

---

## 7. Applications and follow-up work

### 7.1 What a practitioner can use today

Three things in this study are usable independently of its result.

**The neutral-view control is a vendor test.** An allocator evaluating an
"AI-enhanced Black–Litterman" product can ask for the same strategy run with
uninformative views and everything else held fixed. If the product does not
beat that, its performance comes from its structure and its constraints, not
from its model. On our evidence, several published results would not survive
the question.

**The date-clustered Clark–West statistic is a correction worth adopting.**
Any firm testing a cross-sectional forecast against a benchmark on correlated
assets is exposed to the same three- to fourfold inflation. It cost us a
headline result; it is cheap to fix and it changes conclusions.

**The diagnostic triplet — effective degrees of freedom, turnover, attenuation
slope — localises where a signal is lost.** A signal with a high information
coefficient and a slope near zero is being passed to the optimiser at the wrong
scale, which is a shrinkage problem, not a forecasting one.

### 7.2 Follow-up work

**Vary the transmission, not the views.** Forecasts are cached, so sweeping the
cost assumption to find the break-even, relaxing the long-only cap, and scaling
Ω up and down costs about an hour of compute. If value added turns positive at
zero cost, the leak is located precisely and the result becomes constructive
rather than null. This is the immediate next step.

**Shrink views by the measured attenuation slope.** We measure slopes between
0.02 and 0.79; a forecast with a slope of 0.17 is being handed to the optimiser
roughly six times too large. Scaling Q by the trailing slope is a one-line
change with a clear Bayesian reading, and it directly attacks the mechanism
section 5.6 identifies.

**Turnover-aware view construction.** Penalising the change in Q between
rebalances, or netting trades across the view rows, addresses the cost channel
at its source.

**Breadth.** Other universes (international equities, fixed income, multi-asset),
longer horizons where costs matter less, and economic rather than statistical
factor bases, which would let the factor arm inherit a risk premium instead of
only a variance structure.

---

## 8. Conclusions

We set out to test whether factor-level deep-learning views outperform
asset-level deep-learning views in the Black–Litterman model. Four conclusions
follow, in order of confidence.

**The mechanism is real.** Factor views control five times fewer posterior
degrees of freedom and trade 16% less than asset views, exactly as the
structure of the model predicts. H2's mechanism claim is confirmed.

**The performance advantage is not.** ΔIR(B − A) = +0.080 with an interval of
[−0.290, +0.442], at the 77th percentile of a time-shifted placebo. H1 is not
supported, and H3 decomposes into two effects that are individually
indistinguishable from zero. This is a bounded null, not a demonstration of
equivalence — the design cannot resolve an effect this small.

**The null does not depend on weak forecasts.** It holds for three forecasters
spanning 1.55 percentage points of out-of-sample R², including one with
statistically detectable skill. This is stronger than our draft claimed, and it
removes the obvious objection.

**The binding constraint lies elsewhere.** Every cell destroys value against
its own control, for every forecaster, and turnover rises with forecast
strength. Where the literature has been asking which views to generate, the
evidence here says the value is being lost between the view and the position —
in Ω, in the constraints, and in the cost of trading. That is a more useful
place to look, and it is where we would point the next study.

---

## 9. Work plan and contributions

*[Shivanshu — check this against what you and Haastrup actually split; I have
only written down what the earlier submissions record. The collaboration marks
are 24 points and this is the only place in the report that evidences them.]*

The project ran over seven modules from September to November 2026. Topic
selection and the problem statement were written jointly (M1, M2). The
literature review was Shivanshu Garg's; the competitor analysis was Haastrup
Jim's (M3). The implementation was built against a frozen design: every
hyperparameter, the factor count, the sample split and the decision rules were
fixed on 2000–2009 data and hashed into `config/design_freeze.yaml` before the
2010–2024 evaluation sample was run (M4, M5). The draft project, including the
full walk-forward backtest and the first round of statistical testing, was
submitted at M6. M7 responded to supervisor and peer feedback: the Clark–West
inference was corrected, the forecaster ablation and the by-forecaster
portfolio comparison were added, the market analysis was cut, and the report
was condensed to its present length.

Peer review changed the work materially twice. The M5 reviewers identified a
standardisation leak in the ridge benchmark and an inconsistency between the
correlation and covariance spectra; both are now fixed and both are asserted by
unit tests rather than by prose. The M6 feedback asked that the forecast-level
tests carry the conclusions, which is what exposed the pooled-inference error
in section 5.4.

---

## Data and code availability

All data is public: Fama–French industry portfolios from the Kenneth R. French
Data Library and DTB3 from FRED. The complete pipeline — data loader, factor
construction, forecasters, Black–Litterman engine, backtest, evaluation, 32
unit tests, and the scripts that regenerate every table and figure in this
report — is at **https://github.com/⟨username⟩/factor-bl**. `fetch_data.py`
downloads the six raw inputs and verifies each against a frozen SHA-256, so a
reader can confirm they hold the same vintage.

---


---

## References

Bailey, D. H. and López de Prado, M. (2014). The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *The
Journal of Portfolio Management*, 40(5), 94–107.

Black, F. and Litterman, R. (1992). Global Portfolio Optimization. *Financial
Analysts Journal*, 48(5), 28–43.

Board of Governors of the Federal Reserve System (2026). *3-Month Treasury Bill
Secondary Market Rate, Discount Basis (DTB3)*. FRED, Federal Reserve Bank of
St. Louis. Accessed 29 October 2026.

Cheung, W. (2013). The Augmented Black–Litterman Model: A Ranking-Free Approach
to Factor-Based Portfolio Construction and Beyond. *Quantitative Finance*,
13(2), 301–316.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
Schwenk, H. and Bengio, Y. (2014). Learning Phrase Representations Using RNN
Encoder–Decoder for Statistical Machine Translation. *Proceedings of EMNLP*,
1724–1734.

Clark, T. E. and West, K. D. (2007). Approximately Normal Tests for Equal
Predictive Accuracy in Nested Models. *Journal of Econometrics*, 138(1),
291–311.

Diebold, F. X. and Mariano, R. S. (1995). Comparing Predictive Accuracy.
*Journal of Business and Economic Statistics*, 13(3), 253–263.

French, K. R. (2026). *Data Library*. Tuck School of Business, Dartmouth
College. Accessed 29 October 2026.

He, G. and Litterman, R. (1999). *The Intuition Behind Black–Litterman Model
Portfolios*. Goldman Sachs Investment Management Research.

Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural
Computation*, 9(8), 1735–1780.

Idzorek, T. M. (2007). A Step-by-Step Guide to the Black–Litterman Model:
Incorporating User-Specified Confidence Levels. In S. Satchell (ed.),
*Forecasting Expected Returns in the Financial Markets*. Academic Press, 17–38.

Kolm, P. N. and Ritter, G. (2021). Factor Investing with Black–Litterman–Bayes:
Incorporating Factor Views and Priors in Portfolio Construction. *The Journal
of Portfolio Management*, 47(2), 113–126.

Lee, Y., Kim, Y., Kim, J., Kim, S. and Lee, Y. (2025). *LLM-Enhanced
Black–Litterman Portfolio Optimization*. arXiv:2504.14345.

Lin, T. Y.-L., Hu, J. Y.-C., Chiou, P. W. and Lin, P. (2025). Latent Variable
Estimation in Bayesian Black–Litterman Models. *Proceedings of the 42nd
International Conference on Machine Learning*.

Manish and Chahal, R. J. K. (2026). Bridging Behavioral Insights and
Quantitative Finance: AI-Powered Black–Litterman Framework with Technical and
Sentiment Signals. *Research in International Business and Finance*, 84,
103329.

Marčenko, V. A. and Pastur, L. A. (1967). Distribution of Eigenvalues for Some
Sets of Random Matrices. *Mathematics of the USSR-Sbornik*, 1(4), 457–483.

Michaud, R. O. (1989). The Markowitz Optimization Enigma: Is 'Optimized'
Optimal? *Financial Analysts Journal*, 45(1), 31–42.

Newey, W. K. and West, K. D. (1987). A Simple, Positive Semi-Definite,
Heteroskedasticity and Autocorrelation Consistent Covariance Matrix.
*Econometrica*, 55(3), 703–708.

Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap. *Journal of
the American Statistical Association*, 89(428), 1303–1313.

Schönemann, P. H. (1966). A Generalized Solution of the Orthogonal Procrustes
Problem. *Psychometrika*, 31(1), 1–10.

Yuan, J., Jin, L. and Lan, F. (2025). A BL-MF Fusion Model for Portfolio
Optimization: Incorporating the Black–Litterman Solution into Multi-Factor
Model. *Finance Research Letters*, 80, 107464.

Zhao, F. (2023). *Portfolio Construction Using Black–Litterman Model and
Factors*. arXiv:2311.04475.

---

## Figure captions

*(Each figure carries its own axis labels, units and method footnote; the
captions below are what appears beneath the figure in the report.)*

**Figure 1.** The factor count is determined by the data, not chosen: three
correlation eigenvalues clear the Marchenko–Pastur noise edge on the 2000–2009
design sample.

**Figure 2.** Cumulative value added over the neutral-view control. Both arms
lose steadily across the whole evaluation sample.

**Figure 3.** The observed ΔIR against the time-shifted placebo distribution.
It falls at the 77th percentile, against a pre-registered threshold of the
95th.

**Figure 4.** The effect of clustering the Clark–West test by date. Pooling
correlated industry-date pairs inflated the statistic by 3.75× and 4.30× on the
industry targets, and by only 1.01× and 1.03× on the orthogonal factor targets.

**Figure 5.** The target effect across seven configurations. The factor-trained
forecaster beats the asset-trained one on the shared industry target in every
one.

**Figure 6.** The mechanism behind H2: factor views control five times fewer
posterior degrees of freedom and trade 16% less.

**Figure 7.** ΔIR with 95% bootstrap intervals under each of the three
forecasters. Every interval contains zero, and the sign flips under the
strongest forecaster.
