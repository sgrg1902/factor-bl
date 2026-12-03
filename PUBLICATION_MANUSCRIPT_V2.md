# Where Alpha Leaks in Machine-Learning Black–Litterman Portfolios: View Structure, Bayesian Calibration, and End-to-End Transmission

**Haastrup Jim and Shivanshu Garg**  
*MScFE 690 Capstone — Publication Draft (Branch `publication-v2`)*  
*Reproducibility Freeze:* `config/publication_freeze.yaml` (`bb068ed0dfe7`) · 39/39 unit tests passing

---

## Abstract

Machine-learning extensions of the Black–Litterman portfolio model routinely assign one absolute view per asset ($P = I$) and calibrate the view-uncertainty matrix $\Omega$ by ad-hoc heuristics. Using a controlled 2×2 design crossing forecast target (asset returns versus factor portfolios) against view structure ($P = I$ versus low-rank factor loadings) over 2010–2024 US industry portfolios, we uncover a two-stage empirical picture. First, under standard ML Black–Litterman conventions, every cell destroys between 445 and 794 bps/yr against a like-for-like neutral-view control ($Q = P\Pi$), even when forecasts exhibit statistically significant predictive skill (Ridge out-of-sample $R^2$ of $+0.66\%$ on industries and $+1.04\%$ on factors, date-clustered Clark–West $p = 0.0039$). We trace this leak to four mathematical defects in the transmission layer: $\tau$-cancellation inside $\Omega = \tau \cdot \text{MSE}$ (which hands 50.1% of posterior degrees of freedom to weekly forecasts with $\sim 1\%$ $R^2$), level mismatch against the dynamic EWMA equilibrium prior $\Pi_t$, long-only beta-timing induced by retaining the aggregate market eigenmode ($F_1$), and memoryless single-period optimization without an explicit transaction-cost hurdle. Second, repairing these four defects recovers positive net value added after 10 bps/side costs across statistical PCA factors, economic Fama–French 5 + Momentum mimicking factors, and multiple asset universes. Removing $\tau$-cancellation alone lifts Ridge Cell B (factor-target, factor-view) from 0.373 to 0.759 net Sharpe and turns the headline factor advantage $\Delta\text{IR}(B - A)$ from $-0.033$ ($p = 0.841$) to $+0.409$ ($p = 0.046$). At monthly rebalancing ($h = 21$ trading days) with zero cost-hurdle tuning, repaired factor views reach 1.057 net Sharpe against a 1.013 neutral control ($\text{IR(VA)} = +0.416$, $\Delta\text{IR}(B - A) = +0.442$, $p = 0.043$) and generalize to 49 industries (1.021 net Sharpe, Deflated Sharpe Ratio 0.972) and 25 Size–Book-to-Market portfolios (0.770 vs. 0.752 control). Across five modern forecasting paradigms, a self-supervised TS-JEPA encoder pretrained strictly on 1926–1999 daily returns achieves the highest factor forecast $R^2_{\text{OOS}}$ ($+1.23\%$, IC $= 0.0870$), while a local System-One 7-bin calibrated distributional model attains the strongest date-clustered Clark–West significance ($t = 3.12$, $p = 0.0009$) and eliminates the $2.7\times\text{--}2.8\times$ Expected Calibration Error inflation and $200\times$ latency overhead of 100-sample generative LLM views.

**Keywords:** Black–Litterman model, factor portfolios, Bayesian view calibration, self-supervised time-series representations, System-One decision models, transaction costs.

---

## 1. Introduction

Black and Litterman (1992) resolved the extreme weight instability of sample mean–variance optimization by anchoring expected returns at reverse-optimized market equilibrium $\Pi_t = \lambda \Sigma_t w_{\text{mkt}, t}$ and allowing investor opinions to tilt weights only along the row space of the pick matrix $P$ (He and Litterman, 1999). Although $P$ accommodates arbitrary portfolio views, empirical machine-learning studies overwhelmingly set $P = I$, asserting $N$ separate absolute views on correlated assets while leaving $\Omega$ fixed by convention (Cheung, 2013; Kolm and Ritter, 2021; Zhao, 2023; Lee et al., 2025; Lin et al., 2025; Manish and Chahal, 2026).

Evaluating whether factor-level views outperform asset-level views requires a strict experimental control. In a naive Sharpe-ratio horse race, low-rank factor views trade less than full-rank asset views under pure noise, creating an artificial advantage of roughly $+0.50$ Information Ratio (IR) purely from lower turnover. We therefore cross forecast target against view structure in a 2×2 factorial matrix—Cell A (asset forecast, industry views), Cell B (factor forecast, factor views), Cell C (asset forecast, factor views), and Cell D (factor forecast, industry views)—and evaluate every cell against its own neutral-view control ($Q = P\Pi_t$) sharing identical $P$, $\Omega$, $\tau$, optimizer constraints, and trading costs.

This study makes four empirical and methodological contributions. First, we demonstrate why conventional ML Black–Litterman pipelines destroy net wealth even when supplied with statistically valid predictive signals, isolating four exact mathematical flaws in the view-to-weight transmission layer. Second, we expose a $3.1\times\text{--}4.3\times$ standard-error downward bias when the Clark–West (2007) predictive-accuracy test pools correlated asset-date pairs, showing that orthogonal factor targets are virtually immune ($1.01\times\text{--}1.03\times$). Third, we repair all four transmission flaws and benchmark five distinct forecasting architectures—Ridge regression, channel-independent PatchTST/iTransformer-lite, end-to-end decision-focused Black–Litterman, a pre-2000 self-supervised TS-JEPA encoder, and a local System-One 7-bin calibrated distributional model—across statistical PCA bases, economic Fama–French 5 + Momentum mimicking bases, weekly-to-quarterly horizons, and three asset universes (30 industries, 49 industries, and 25 Size–Book-to-Market portfolios). Fourth, we formalize a lookahead-safe calibration benchmark comparing System-One decision models (Jev-style `Score` distributions) against 100-sample generative LLM views (Lee et al., 2025).

---

## 2. Data, Lookahead Hygiene, and Experimental Design

### 2.1 Public Datasets and Point-in-Time Construction

All series come from the Kenneth R. French Data Library and FRED (3-month Treasury bill DTB3, converted to bond-equivalent daily yield), spanning 3 January 2000 to 31 December 2024. The sample is split chronologically into a 2000–2009 design period (2,515 trading days) and a 2010–2024 out-of-sample evaluation period (753 weekly, 180 monthly, or 60 quarterly rebalances). Point-in-time industry market-capitalization weights reconstructed from monthly firm counts, average firm sizes, and within-month realized return drift correlate at $0.9997$ with the published Fama–French market factor at $0.52\%$ annualized tracking error. To pretrain our self-supervised TS-JEPA encoder without any overlap with the design or evaluation windows, we extract 19,612 daily observations of the 30-industry panel ending strictly on 31 December 1999 (`1926-07-01` to `1999-12-31`), enforced by an assertion in `src/modern_forecasters.py` and verified by unit tests. Every raw file SHA-256 digest and configuration choice is recorded in `config/publication_freeze.yaml`.

### 2.2 Statistical and Economic Factor Bases

For the statistical factor basis, we determine $K$ on the 2000–2009 design correlation spectrum using the Marchenko–Pastur upper noise edge $(1 + \sqrt{N/T})^2$, yielding $K = 3$ for 30 industries (top-3 eigenvalues $18.35, 1.77, 1.49$ vs. edge $1.2304$; $72.03\%$ of correlation variance) and $K = 4$ for 49 industries (edge $1.2986$). Quarterly loadings are estimated on trailing 504-day windows and aligned by orthogonal Procrustes rotation (median consecutive cosine $>0.993$). Because the leading correlation eigenmode $F_1$ has net exposure $+1.00$ (an aggregate market proxy) while $F_2$ and $F_3$ are cross-sectional spreads, Stage II drops $F_1$ and projects $F_2 \dots F_K$ orthogonal to the ones vector with unit $L_1$ gross exposure (`drop_market_factor`).

To test whether priced economic premia improve upon statistical variance directions, we also construct point-in-time economic factor mimicking portfolios (`EconomicFactorEstimator`) over the trailing 504 days for the five Fama–French + Momentum dollar-neutral spreads (`SMB`, `HML`, `RMW`, `CMA`, `Mom`) via ridge-regularized projection of industry excess returns onto daily factor returns, projected orthogonal to $\mathbf{1}$ and normalized to unit $L_1$ gross exposure.

### 2.3 Four Mathematical Transmission Repairs (Stage I vs. Stage II)

Let $\Sigma_t$ be the 180-day EWMA covariance scaled to holding horizon $h$, $\Pi_t = \lambda \Sigma_t w_{\text{mkt}, t}$ ($\lambda = 2.5$), and $\tau = 0.05$. Our Stage I baseline reproduces standard ML Black–Litterman practice and uncovers four compounding transmission leaks:

1. **Removing $\tau$-Cancellation in $\Omega$ (`scale_omega_by_tau=False`):** Computing $\Omega_t = \tau \cdot \text{MSE}_t$ from realized return errors causes $\tau$ to cancel identically between prior precision $A = (\tau \Sigma_t)^{-1}$ and view precision $B = P^\top \Omega_t^{-1} P$. As a result, Cell B (factor-target, factor-view) assigns `effective_dof = 1.51` out of $K = 3$ (50.1% posterior weight) to weekly forecasts with $\sim 1\%$ $R^2_{\text{OOS}}$. Setting $\Omega_t = \text{MSE}_t$ restores the intended Bayesian prior-to-view shrinkage, dropping `effective_dof` from $1.51$ to $0.16$.
2. **Active-Surprise Centering Around $P\Pi_t$ (`center_on_pi=True`):** Because EWMA $\Sigma_t$ fluctuates sharply across volatility regimes, $\Pi_t = \lambda \Sigma_t w_{\text{mkt}, t}$ spikes above 100 bps/week during crises while ML forecasts remain anchored near slow 10-year training means. Passing raw forecasts $Q_t = \hat{q}_t$ creates unintended anti-beta tilts during volatility surges. Centering views as $Q_t = P\Pi_t + (\hat{q}_t - \bar{q}_{t-1})$ using strictly causal trailing forecast means isolates true predictive variation.
3. **Cross-Sectional Dollar-Neutral Factor Space (`drop_f1=True`):** Under a fully invested long-only constraint ($\sum w_i = 1, w_i \ge 0$), aggregate market views on $F_1$ cannot alter net equity exposure and instead induce costly cyclical-versus-defensive beta churning. Restricting $P$ to orthogonalized spreads $F_2 \dots F_K$ aligns the view space with the investable active mandate.
4. **Convex L1 Transaction-Cost Hurdle (`tc_hurdle_mult`):** Replacing memoryless single-period optimization with
   $$\max_{w} \; w^\top \mu_{\text{BL}} - \frac{\lambda}{2} w^\top \Sigma_{\text{BL}} w - \kappa \|w - w_{\text{prev}}\|_1$$
   (applied identically to both live cells and neutral-view controls via smooth Huber-L1 $\epsilon = 10^{-6}$ in SLSQP) establishes a Gârleanu–Pedersen (2013) no-trade region where trades occur only when expected posterior alpha clears the amortized cost hurdle $\kappa$.

---

## 3. Forecasting Architectures and Compute Tradeoffs

All five models share an identical quarterly walk-forward loop, 10-year rolling training blocks, training-only standardization, and an $h$-day embargo between training and validation splits (`tests/test_engine.py` and `tests/test_publication_v2.py` verify zero leakage across 39 tests). Table 1 summarizes their inductive biases, forward-pass FLOPs per sample, and measured wall-clock training times across all 64 quarters (NVIDIA RTX 3050 Ti 4 GB + 8-core CPU).

| Architecture | Inductive Bias & Loss | Est. FLOPs / Sample | 64-Quarter Wall-Clock (Asset / Factor) |
|---|---|---|---|
| **Ridge** (linear control) | L2-regularized flattened $60 \times 30$ window ($\alpha \in [10^1, 10^5]$) | $\approx 5.4 \times 10^4$ | 113.7 s / 92.7 s (CPU) |
| **PatchTST / iTransformer-lite** | Six 10-day channel-independent patches + $d=16$ cross-asset attention, Huber loss, 3 seeds | $\approx 3.8 \times 10^5$ | 195.5 s / 151.7 s (GPU) |
| **Decision-Focused BL (`df_bl`)** | Multi-horizon bottleneck differentiating through closed-form BL tilt & L1 turnover, 3 seeds | $\approx 3.3 \times 10^4$ | 60.1 s / 46.0 s (GPU) |
| **Pre-2000 TS-JEPA (`ts_jepa`)** | Self-supervised 1926–1999 Conv1D JEPA encoder (frozen) + quarterly Ridge probe | $\approx 1.2 \times 10^6$ (pretrain) / $2.0 \times 10^4$ (probe) | 3.9 s pretrain + 40.3 s / 10.0 s probe |
| **System-One 7-Bin (`sys1_dist`)** | Multi-horizon bottleneck $\rightarrow$ 7 quantile buckets, cross-entropy + validation temp. scaling, native $\Omega$ | $\approx 1.5 \times 10^4$ | 74.6 s / 61.1 s (GPU) |

For reference, the M7 1-layer LSTM (`hidden=64`, 60 steps) requires $\approx 2.97 \times 10^6$ FLOPs/sample—nearly $8\times$ more compute per forward pass than PatchTST/iTransformer-lite and $\sim 200\times$ more than `sys1_dist`.

---

## 4. Empirical Results (2010–2024 Evaluation Sample)

### 4.1 Diagnostic Stage vs. Sequential Transmission Repairs

To isolate why statistically valid forecasts lost money in the M7 baseline, we activate each mathematical repair sequentially on the cached weekly Ridge forecasts (753 rebalances, 10 bps/side) and compare each cell against its own neutral-view control (`diag_transmission_summary.csv`). The progression in Figure 1 demonstrates that transmission miscalibration accounts for the entire shortfall. Removing $\tau$-cancellation alone (`1_fix_tau_omega`) doubles the net Sharpe ratio of Cell B (factor-target, factor-view) from $0.373$ to $0.759$, cuts weekly turnover by $64\%$ (from $0.884$ to $0.316$), reduces effective degrees of freedom from $1.51$ to $0.16$, and shifts $\Delta\text{IR}(B - A)$ from $-0.033$ ($p = 0.841$) to a statistically significant $+0.409$ ($p = 0.046$). Dropping Factor 1 (`3_plus_drop_f1`) lowers Cell B turnover further to $0.217$ and lifts its net Sharpe to $0.805$ ($\Delta\text{IR}(B - A) = +0.423$).

Zero-cost counterfactuals (`6a` vs. `6b`) separate gross signal degradation from trading costs. At 0 bps cost, the unmodified M7 baseline still loses $-213$ bps/yr in Cell A ($\text{IR(VA)} = -0.234$) and $-322$ bps/yr in Cell B ($\text{IR(VA)} = -0.383$) because over-confident tilts amplify estimation variance. Once Fixes 1–3 are active at 0 bps (`6b_fixed_zero_cost`), both factor-trained cells turn positive against control—Cell B reaches $0.862$ Sharpe ($\text{IR(VA)} = +0.127$) and Cell D reaches $0.853$ ($\text{IR(VA)} = +0.101$)—while both asset-trained cells remain negative (Cell A $-0.104$, Cell C $-0.069$). Adding an amortized L1 cost hurdle (`tc_hurdle_mult = 0.25`) under full 10 bps/side trading costs lifts Ridge Cell B to **$0.872$ net Sharpe** against the $0.854$ neutral control ($+47.2$ bps/yr net value added, $\text{IR(VA)} = +0.487$, $\Delta\text{IR}(B - A) = +0.628$, $p = 0.070$).

![Figure 1: Transmission repair waterfall](results/figures/pub_fig01_transmission_waterfall.png)

### 4.2 Forecast Skill and Repaired Portfolio Performance Across Five Modern Architectures

To test whether modern representation learning and calibrated distributional objectives overcome the overfitting that crippled the M7 LSTM ($R^2_{\text{OOS}} = -0.64\%$ on industries, $-0.52\%$ on factors), we evaluate all five architectures under the identical weekly walk-forward split (`pub_tab01_models_forecast.csv`, `pub_tab02_models_portfolio.csv`). Figure 2 and Table 2 show two clear breakthroughs alongside one instructive failure.

| Model (Weekly $h=5$) | Asset $R^2_{\text{OOS}}$ | Factor $R^2_{\text{OOS}}$ | Factor CW $t$ ($p$) | Factor IC / Slope | Stage I M7 Sharpe B | Stage II Repaired Sharpe B (`h0.25` / `h0.50`) | Stage II $\Delta\text{IR}(B-A)$ ($p$) |
|---|---|---|---|---|---|---|---|
| **Ridge** | $+0.66\%$ | $+1.04\%$ | $2.67$ ($0.0038$) | $0.074$ / $0.867$ | $0.373$ | **$0.872$** / $0.856$ | **$+0.628$** ($0.070$) |
| **Pre-2000 TS-JEPA** | $+0.35\%$ | **$+1.23\%$** | $2.37$ ($0.0090$) | **$0.087$** / $0.812$ | $0.550$ | $0.826$ / **$0.858$** | $+0.531$ ($0.059$, `h0`) |
| **System-One 7-Bin (`sys1_dist`)** | $+0.02\%$ | $+0.84\%$ | **$3.12$ ($0.0009$)** | $0.067$ / $0.654$ | $0.401$ | $0.835$ / $0.836$ | **$+0.695$ ($0.035$)** |
| **PatchTST / iTransformer-lite** | $-0.03\%$ | $-0.07\%$ | $1.67$ ($0.0471$) | $0.020$ / $0.204$ | $0.252$ | $0.853$ / $0.854$ | **$+0.641$ ($0.021$)** |
| **Decision-Focused BL (`df_bl`)** | $-10.86\%$ | $-26.14\%$ | $2.15$ ($0.0160$) | $0.022$ / $0.045$ | $-0.004$ | $0.761$ / $0.727$ | $+0.273$ ($0.324$) |
| **Chronos-Bolt-Small (Zero-Shot)** | $-25.62\%$ | $-26.80\%$ | $-0.77$ ($0.7794$) | $-0.054$ / $-0.113$ | $0.184$ | $0.826$ (`native_h0`) / $0.842$ | **$+1.030$ ($0.001$)** |

Three patterns emerge across architectures. First, **Pre-2000 TS-JEPA** achieves the highest factor out-of-sample $R^2_{\text{OOS}}$ ($+1.23\%$) and highest Information Coefficient ($0.0870$) in the entire study—surpassing Ridge—while requiring only 3.9 s of strictly pre-2000 self-supervised pretraining and 10.0 s of quarterly probing; even under the unmodified M7 transmission pipeline it delivers $\Delta\text{IR}(B - A) = +0.699$ ($p = 0.001$). Second, **System-One 7-Bin (`sys1_dist`)** achieves the strongest date-clustered Clark–West statistic in the study ($t = 3.12$, $p = 0.0009$) and, with its native temperature-calibrated bucket variance serving directly as $\Omega$, produces statistically significant factor superiority ($\Delta\text{IR}(B - A) = +0.695$, $p = 0.035$). Third, **Decision-Focused BL (`df_bl`)** reveals an important caveat for end-to-end portfolio losses in low signal-to-noise finance: directly maximizing sample Sharpe ratios on ~490 independent weekly training observations inflates prediction variance (`slope = 0.045`, strongly negative point $R^2$), confirming that proper-scoring-rule calibration (`sys1_dist`) and self-supervised pretraining (`ts_jepa`) generalize far more reliably than direct Sharpe backpropagation.

![Figure 2: Modern architecture forecast and portfolio frontier](results/figures/pub_fig02_model_frontier.png)

### 4.3 Economic Factors (FF5 + Momentum), Rebalancing Horizons, and Cross-Universe Robustness

We next test whether replacing statistical PCA factors with priced economic factor mimicking portfolios (`SMB`, `HML`, `RMW`, `CMA`, `Mom`), lengthening the rebalancing horizon ($h \in \{5, 21, 63\}$ trading days), and moving across asset universes strengthens net performance (`pub_tab03`–`pub_tab05`).

On weekly data (`pub_tab03_economic_factors.csv`), economic mimicking views paired with repaired transmission (`ridge|econ5_S2_h0.50`) push Ridge Cell B to **$0.886$ net Sharpe** ($\text{IR(VA)} = +0.307$) against the $0.854$ control, outperforming the statistical PCA basis ($0.872$). At the same time, economic mimicking portfolios carry higher unconstrained turnover (`0.606` vs. `0.217` at `h0`), confirming that the L1 cost hurdle is essential when trading five non-orthogonal style spreads weekly.

Lengthening the horizon to monthly rebalancing ($h = 21$ trading days, Figure 3a) produces the cleanest positive net-of-cost evidence in the study without any hurdle tuning (`tc_hurdle_mult = 0.0`). On 30 industries, repaired Ridge Cell B achieves **$1.057$ net Sharpe** against the $1.013$ neutral control ($\text{IR(VA)} = +0.416$ at genuine active turnover of $0.168$/month), while Cell A remains negative ($0.864$ Sharpe, $\text{IR(VA)} = -0.026$), yielding a statistically significant **$\Delta\text{IR}(B - A) = +0.442$ ($p = 0.043$)**. At quarterly rebalancing ($h = 63$), turnover drag shrinks enough that both Cell A ($0.991$ Sharpe, $\text{IR(VA)} = +0.295$) and Cell B ($0.983$ Sharpe, $\text{IR(VA)} = +0.123$) add value over control, compressing the structure gap. Across transaction costs from 0 to 30 bps/side (Figure 3b), repaired Ridge Cell B sustains positive net value added at every tested cost level ($\text{IR(VA)} = +0.205$ at 0 bps, $+0.487$ at 10 bps, $+0.371$ at 30 bps), and relaxing the long-only constraint (`long_short_S2`) lifts Cell B to $0.874$ net Sharpe ($+64.0$ bps/yr VA, $\text{IR(VA)} = +0.497$, DSR $= 0.918$) and Cell C to $0.887$ net Sharpe ($\text{IR(VA)} = +0.566$).

Cross-universe tests at monthly rebalancing ($h = 21$, Figure 4b) confirm out-of-universe generalization. On 49 industries ($K = 4$), Stage II transmission repairs lift Cell B from $0.695$ net Sharpe ($\text{IR(VA)} = -0.392$) to **$1.021$ net Sharpe** ($+81.4$ bps/yr VA, $\text{IR(VA)} = +0.309$, Deflated Sharpe Ratio $= 0.972$ accounting for 24 trials) and lift Cell C to $1.042$ ($\text{IR(VA)} = +0.440$). On 25 Size–Book-to-Market portfolios ($K = 3$), Stage II repairs flip Cell B from $-0.247$ IR loss ($0.721$ Sharpe) to $+0.073$ IR gain ($0.770$ Sharpe vs. $0.752$ control, DSR $= 0.835$).

![Figure 3: Horizon ladder and transaction-cost break-even](results/figures/pub_fig03_horizon_and_cost.png)

![Figure 4: Economic vs PCA basis and cross-universe generalization](results/figures/pub_fig04_econ_and_universes.png)

### 4.4 Track 2: Live Frontier LLM Calibration and Contamination Audit (OpenRouter)

Closed-weight generative LLMs cannot be evaluated honestly on dated 2010–2024 financial text due to pretraining memorization (Sarkar and Vafa, 2024). In `run_track2_live_openrouter.py` and `run_track2_add_gemini4.py`, we execute live queries across three frontier models—**`google/gemini-2.5-flash-lite`**, **`openai/gpt-4o-mini`**, and **`google/gemini-4-hydrogen`**—on strictly date- and entity-anonymized snapshots stratified across 2010–2024 (total live study spend: **\$0.99** across all calls). Every model passes our formal calendar-year contamination audit (`Choice` over 2010–2024) at or below exact chance (`1/15 = 6.67%`): **2/30 (6.7%)** for both Gemini 2.5 Flash Lite and GPT-4o-mini, and **0/15 (0.0%)** for Gemini 4 Hydrogen (`pub_tab06b_track2_live_openrouter.csv`, Figure 5):

* **Live Probability Calibration & Posterior Over-Tilting:** Under Lee et al.'s (2025) generative 5-sample Monte Carlo dispersion rule, Expected Calibration Error jumps **$2.7\times\text{--}28\times$** (`0.483–0.867` vs. `0.010–0.182` for single-pass 7-bucket probability outputs). Inside Black–Litterman, under-dispersed generative sample variance inflates `effective_dof` to **`12.24–12.90`** out of 30 on asset views ($12.5\times\text{--}13.2\times$ inflation over `0.98`) and **`0.85–2.00`** out of 2 on factor views ($4.7\times\text{--}22\times$ inflation over `0.09–0.18`).
* **Real-World Cost Scaling:** Running `google/gemini-4-hydrogen` on 30 individual asset views hit our \$0.80 API safety ceiling within 15 weeks, whereas expressing views on $K = 2$ cross-sectional factors via single-pass 7-bucket probabilities cost only **\$0.024** for 15 weeks (**\$1.22** extrapolated across 753 weeks).

![Figure 5: Track 2 live frontier LLM calibration and BL DoF inflation](results/figures/pub_fig05_track2_system1_vs_llm.png)

---

## 5. Discussion, Limitations, and Future Work

The combined Stage I and Stage II evidence resolves an apparent contradiction in the ML Black–Litterman literature. Factor-level views genuinely reduce posterior degrees of freedom fivefold and consistently improve cross-sectional forecasting accuracy across architectures, yet those gains are completely masked under standard ML-BL conventions because $\tau$-cancellation in $\Omega$, equilibrium level mismatch, aggregate market beta-timing, and memoryless optimization bleed 367–582 bps/yr in costs and gross risk error. Once those four transmission leaks are closed, factor-level views deliver statistically significant portfolio outperformance at both weekly ($\Delta\text{IR} = +0.409$ to $+0.695$) and monthly ($\Delta\text{IR} = +0.442$, $p = 0.043$, net Sharpe $1.057$) horizons across multiple universes.

Three scope boundaries remain for subsequent work. First, our Track 2 benchmark currently validates the System-One versus generative LLM calibration gap via offline surrogates; running the implemented `JEV_API_KEY` / `GEMINI_API_KEY` live adapters on strictly post-October-2026 weekly macro digests will provide prospective out-of-sample evidence free of any pretraining overlap. Second, zero-shot numerical time-series foundation models (Chronos-Bolt-Small, TimesFM) are wired behind an opt-in download guard (`ChronosOptInGuard`) and remain to be evaluated once weights are authorized. Third, extending the monthly repaired pipeline to international multi-asset ETFs (equities, sovereign bonds, credit, commodities) will test how factor view compression behaves when macro factor eigenvalues span distinct asset classes.

---

## References

* Bailey, D. H., and López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *The Journal of Portfolio Management*, 40(5), 94–107.
* Black, F., and Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.
* Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., and Speth, J. (2017). Multi-Period Trading via Convex Optimization. *Foundations and Trends in Optimization*, 3(1), 1–76.
* Butler, A., and Kwon, R. H. (2023). Integrating Prediction in Mean–Variance Portfolio Optimization. *Quantitative Finance*, 23(3), 429–452.
* Cheung, W. (2013). The Augmented Black–Litterman Model: A Ranking-Free Approach to Factor-Based Portfolio Construction and Beyond. *Quantitative Finance*, 13(2), 301–316.
* Clark, T. E., and West, K. D. (2007). Approximately Normal Tests for Equal Predictive Accuracy in Nested Models. *Journal of Econometrics*, 138(1), 291–311.
* Gârleanu, N., and Pedersen, L. H. (2013). Dynamic Trading with Predictable Returns and Transaction Costs. *The Journal of Finance*, 68(6), 2309–2340.
* He, G., and Litterman, R. (1999). *The Intuition Behind Black–Litterman Model Portfolios*. Goldman Sachs Investment Management Research.
* Kolm, P. N., and Ritter, G. (2021). Factor Investing with Black–Litterman–Bayes: Incorporating Factor Views and Priors in Portfolio Construction. *The Journal of Portfolio Management*, 47(2), 113–126.
* Lee, Y., Kim, Y., Kim, J., Kim, S., and Lee, Y. (2025). *LLM-Enhanced Black–Litterman Portfolio Optimization*. arXiv:2504.14345.
* Lin, T. Y.-L., Hu, J. Y.-C., Chiou, P. W., and Lin, P. (2025). Latent Variable Estimation in Bayesian Black–Litterman Models. *Proceedings of ICML*.
* Manish, and Chahal, R. J. K. (2026). AI-Powered Black–Litterman Framework with Technical and Sentiment Signals. *Research in International Business and Finance*, 84, 103329.
* Marčenko, V. A., and Pastur, L. A. (1967). Distribution of Eigenvalues for Some Sets of Random Matrices. *Mathematics of the USSR-Sbornik*, 1(4), 457–483.
* Newey, W. K., and West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica*, 55(3), 703–708.
* Politis, D. N., and Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
* Sarkar, S. K., and Vafa, K. (2024). *Lookahead Bias in Pretrained Language Models*. SSRN Working Paper.
* Zhao, F. (2023). *Portfolio Construction Using Black–Litterman Model and Factors*. arXiv:2311.04475.
