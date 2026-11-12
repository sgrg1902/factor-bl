# Solution Design Document

**Factor-level views from deep learning in the Black–Litterman model**
MScFE 690 Capstone · Group 17865 · Haastrup Jim and Shivanshu Garg

---

**The problem.** An investment manager who wants to use a machine-learning
forecast inside a portfolio model must decide how to hand the forecast over.
The standard approach gives the model one opinion per holding: thirty
industries, thirty opinions. The alternative gives it a handful of opinions
about broad market themes instead — "cyclical sectors will beat defensive
ones" rather than thirty separate industry calls. Practitioners pick the first
almost without exception, and the papers that use it do not say why. The choice
is not cosmetic: thirty opinions give the portfolio thirty ways to move, each
estimated from noisy data, while three give it three, each estimated from far
more information. One of those should produce steadier portfolios. Nobody had
tested which.

**What we built.** A controlled experiment, not a trading product. A data layer
reads thirty US industry portfolios, the market return and the three-month
Treasury bill rate from public sources, and reconstructs each industry's share
of the market at every past date using only information available then. A
theme-finder separates genuinely distinct market movements from ones that only
look distinct because of noise; it found three. Two forecasting networks are
then trained on identical data — one predicts the thirty industries, the other
the three themes — and a portfolio engine turns either forecast into weekly
holdings, after trading costs. Crossing the two forecasts with the two ways of
expressing an opinion gives four portfolios, which separates the effect of the
opinion structure from the effect of what the forecaster was trained on. That
separation is what makes this an experiment rather than a demonstration.

**The part that makes the answer trustworthy.** Each of the four portfolios is
run a second time with its forecasts replaced by deliberately uninformative
ones, everything else held identical, and judged against that twin rather than
against the other portfolios. This matters more than it sounds. Our early
testing showed that a three-opinion portfolio beats a thirty-opinion one by a
comfortable margin even when both are fed pure noise, simply because it trades
less. Without the control we would have measured that and called it skill.

**What we found.** The structure behaves exactly as the theory predicts: the
three-opinion portfolio moves about a fifth as much of the portfolio and trades
roughly 16 per cent less. It does not make money. The performance gap between
the two approaches is small, its confidence range comfortably includes zero,
and it sits in the middle of what deliberately scrambled forecasts produce.
The more useful finding is where the value actually goes. Every version we
tested loses to its uninformative twin — including the one driven by our best
forecaster, a simple linear model that predicts returns to a statistically
detectable standard. Stronger forecasts produce more trading, and the trading
costs more than the forecasts are worth. The bottleneck is not how the opinions
are shaped, and not how good the forecasts are; it is what happens between the
opinion and the trade.

**What it is good for.** For a manager, the reading is that effort spent
restructuring views is misdirected until the implementation layer — position
limits, confidence settings, trading costs — has been examined. For a
researcher, the controlled design and the uninformative-twin benchmark are
reusable: any claim that a new view-generation method improves a portfolio can
be checked against them, and several published claims would not survive it.

**What it is not.** Not a trading strategy, never run on live money, and
limited to one asset universe over one fifteen-year window. The portfolio
comparison is underpowered by construction, which is why our conclusions rest
on the forecast-accuracy tests rather than on the performance numbers alone.
