# JPM Submission Fix Checklist

Source: acceptance assessment and fix plan of 2026-12-06 (owner answers recorded
inline). Every item stays on this list until it is marked DONE or the owner
drops it. Status values: DONE, TODO, DEFERRED (owner decision pending), OWNER
(action outside the repo).

## A. Risks of rejection before review

| # | Fix | Status | Notes |
|---|-----|--------|-------|
| A1 | Cut main text from about 5,700 words toward the 4,000-word JPM target | DEFERRED | Owner: ignore page limit for now, decide later. Candidates to move to an online supplement: protocol detail, multiple-testing section, exploratory history, date-clustering tangent. |
| A2 | Reduce academic register: plain names for windows (BACKWARD, RETEST, SELECTION, FORWARD), fewer bare hypothesis codes, SHA-256 hash out of body text | see A2a-A2c | Moving Romano-Wolf/SPA/DSR and date-clustering paragraphs to a supplement is part of A1. |
| A2a | Replace capitalised window names with plain names in text and exhibits | DONE | Window codes replaced in text, exhibits, and table generator (`plain_window_names`). |
| A2b | Pair hypothesis codes with plain descriptions; keep codes only in the scorecard exhibit | DONE | Hypothesis list now describes H1, H1-C, H1b in words. |
| A2c | Remove SHA-256 hash from body text (keep in Disclosures and scorecard note) | DONE | Body text mentions a stored hash only; SHA stays in Disclosures and scorecard note. |
| A3 | Introduction opens with the main finding, research chronology moved later | DONE | Intro P1 ends with the finding; chronology paragraph moved to Sample Windows subsection. |
| A4 | Delete "Target Journal" line from title page | DONE | Line deleted. |
| A5 | Replace third key takeaway (view centring) with the practitioner lesson | DONE | Commit pending with manuscript. |

## B. Risks once it reaches referees

| # | Fix | Status | Notes |
|---|-----|--------|-------|
| B1a | Cite Grinold and Kahn (2000): timing versus selection, alpha neutralisation, benchmark timing | DONE | Cited without chapter numbers (chapters unverified). |
| B1b | Extend He and Litterman (1999) unconstrained-solution point | DONE | Related Literature. |
| B1c | Move invariance proof to a short appendix lemma labelled standard | DONE | Appendix section "Invariance to a Common Shift in Expected Returns" (label sec:lemma), labelled standard, cites Grinold and Kahn. |
| B1d | Claim novelty only for measurements (IC 0.157 vs 0.004, beta timing +143.8 vs residual -26.8 bps/yr, same failure in factor views) | DONE | Contribution sentence and Related Literature. |
| B1e | Search Black-Litterman literature before claiming the view-centring head start (+0.412 IR) as new | DONE | Checked: paper reports the head start as a property of its own pipeline asymmetry and credits view centring to Da Silva et al. (2009); no novelty claim made. |
| B2a | Add Rapach et al. (2019), Pyo and Lee (2018), Kara et al. (2019), Barua and Sharma (2022), Hong et al. (2007), Rapach et al. (2010) | DONE | DOIs verified on Crossref. |
| B2b | Add Moskowitz and Grinblatt (1999) and Kelly, Malamud and Zhou (2024) | DONE | Both added (Crossref-verified) and cited in Related Literature and the overlay section. |
| B2c | Do not describe Pyo and Lee, Kara et al., Barua and Sharma beyond their titles until full texts are read | DONE | Phrase removed; the three papers are cited without description. |
| B2d | Read full texts into `Literature Review/` | PARTIAL | Kelly et al. (2024, published version) and Hong et al. (2002 working paper) downloaded and checked against our sentences; Kelly sentence sharpened. Still missing: Rapach et al. (2019, open copy at ink.library.smu.edu.sg/lkcsb_research/7672 blocks scripts), Moskowitz and Grinblatt (1999), Rapach, Strauss and Zhou (2010), Pyo and Lee (2018), Kara et al. (2019), Barua and Sharma (2022). |
| B2e | Positive control (lasso PC-1, demeaned ridge PC-2), pre-registered | DONE | Commits f249d14, 7696821, fc7a0e1, a407e42. |
| B3a | Title built around the finding, "cool" style | DONE | Title: "Rank, Don't Time: Which Forecast Skill Pays in Black--Litterman Portfolios". |
| B3b | Replace loose "machine-learning" / "validated" wording with named models and windows | DONE | Our own claims name ridge, neural-network and lasso models; "machine-learning" kept only for the literature and practice. |
| B3c | Window-dependence sentence in abstract and takeaway 1 (ridge loses to historical mean on 2010-2024, R2 -4.48%) | DONE | Abstract states the 2010--2024 loss to the historical average (179 words). |
| B4 | Timing-overlay exhibit, pre-registered | DONE | Exhibit "Routing Ridge Market Forecasts..." |

## C. Credibility items

| # | Fix | Status | Notes |
|---|-----|--------|-------|
| C1 | Code URL github.com/sgrg1902/factor-bl must be live at submission | OWNER | Owner: the other repo will be updated. Keep URL. |
| C2 | Zenodo archive promise | DONE | Owner: no Zenodo for now. Promise removed; paper points to GitHub only. |
| C3 | AI disclosure sentence | DONE | Owner: keep as written. |
| C4 | One name for Factors 2 and 3 ("industry-rotation factors") across takeaways, text and Exhibit 5 figure | DONE | "industry-rotation factors" in text; Exhibit 5 figure relabelled and regenerated. |
| C5 | State expanding historical-mean start date (January 1955) | DONE | January 1955 start stated in Exhibit 1 note, forecast-evidence text, and overlay note. |
| C6 | Author name "Pearse Jim" on the paper | DONE | Owner confirmed intended. |
| C7 | Commit WorldQuant University removal edits | DONE | Committed with the manuscript revision. |
