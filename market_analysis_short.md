# Market analysis — shortened

Ivan's note: *"the market analysis is longer than it needs to be."*

Your current section is **384 words** across three paragraphs. Two replacement
drafts below, both in your voice. I have not touched the report — paste
whichever you prefer.

---

## What the section actually has to do

Three things, and nothing else:

1. Establish that fees are under pressure, so cost matters as much as return.
2. Connect that to **this specific modelling choice** — the thing you test
   changes turnover and model count, not just performance.
3. Establish that Black–Litterman engines are genuinely in production, so the
   question is live.

Everything else in the current section is decoration: the ETF total, the
passive-crossover date, Wealthfront's platform AUM, the open-source optimiser
aside, and the "research track so viability is adoption" sentence — that last
one belongs in the competitor section, where you already make the same point.

---

## Option A — 168 words (recommended)

Keeps the diagnostic figure, which is the only number in the section that is
*yours* rather than someone else's.

> Asset management is under fee pressure. Global AUM rose 11% in 2025 to
> $147tn, but over 80% of that came from market levels rather than from the
> managers, and margins are back at the 30% level they were in 2010 as costs
> have outpaced revenues (BCG 2025). 89% of managers report pressure on
> profitability (PwC 2025).
>
> That matters here for one specific reason. When fees are squeezed, the step
> that turns a forecast into a position has to defend itself on cost as well
> as on return. Portfolio construction is that step, and the choice we test,
> i.e. what the views are expressed on, changes turnover and the number of
> models a team has to run, not just performance. On our design sample
> diagnostics (Section 9.4), setting P = I with a conventional Ω, which is
> what the literature does, roughly doubles noise driven tracking error and
> more than triples noise driven turnover against factor views of the same
> forecast quality, and the gap widens with the size of the universe.
> Black–Litterman engines are in production at quantitative managers and at
> digital advisers (Wealthfront 2025), so the question is a live one.

## Option B — 96 words (if you want it really tight)

> Asset management is under fee pressure. Global AUM rose 11% in 2025 to
> $147tn, but over 80% of that came from market levels rather than from the
> managers, and 89% of managers report pressure on profitability (BCG 2025;
> PwC 2025). When fees are squeezed, the step that turns a forecast into a
> position has to defend itself on cost, not just on return. That is exactly
> what we test: on our design sample diagnostics (Section 9.4), the P = I
> convention roughly doubles noise driven tracking error and more than triples
> noise driven turnover against factor views of the same forecast quality.
> Black–Litterman engines are in production at quantitative managers and
> digital advisers (Wealthfront 2025), so the question is live.

---

## Citations you can drop

If you take Option B, these become unused and should come out of the
reference list: **ETFGI (2026)** and **Sabban (2024)**. Option A also drops
both. BCG, PwC and Wealthfront stay in either case.

## One thing worth keeping an eye on

The sentence about doubling tracking error and tripling turnover is the
strongest line in the section, because it is a measurement from your own
pipeline rather than an industry statistic. Whatever else you cut, keep that.
