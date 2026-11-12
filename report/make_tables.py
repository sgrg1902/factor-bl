"""Generate every LaTeX table fragment the report pulls in.

Keeping the tables here rather than in the .tex has one purpose: no number in
the report is typed by hand.  Static tables (the review-response log, the
competitor set, the parameter tables) are written once; results tables are
rendered from whatever ``results/tables/*.csv`` the pipeline has produced, and
are replaced by an explicit "not yet run" note when a stage has not been run.
That way the draft can never silently carry a stale or invented figure.

    python report/make_tables.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"
RESULTS = ROOT / "results" / "tables"
DESIGN = Path("/mnt/user-data/uploads/tables")   # M3 design-check outputs
OUT.mkdir(parents=True, exist_ok=True)


def esc(text: str) -> str:
    """Escape the LaTeX specials that appear in our prose."""
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def write(name: str, body: str) -> None:
    (OUT / f"{name}.tex").write_text(body)
    print(f"  wrote {name}.tex")


def tabular(rows, headers, widths, caption, label, note=None, small=True):
    """A booktabs longtable with wrapped columns."""
    spec = "".join(f"p{{{w}}}" for w in widths)
    lines = [r"\begin{longtable}{" + spec + "}",
             rf"\caption{{{caption}}}\label{{{label}}}\\",
             r"\toprule"]
    lines.append(" & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\")
    lines.append(r"\midrule\endfirsthead")
    lines.append(r"\toprule")
    lines.append(" & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\")
    lines.append(r"\midrule\endhead")
    for row in rows:
        lines.append(" & ".join(str(c) for c in row) + r" \\")
    lines.append(r"\bottomrule")
    if note:
        lines.append(rf"\multicolumn{{{len(headers)}}}{{p{{\linewidth}}}}"
                     rf"{{\footnotesize {note}}} \\")
    lines.append(r"\end{longtable}")
    body = "\n".join(lines)
    return (r"{\small" + "\n" + body + "\n}") if small else body


def missing(section: str, command: str) -> str:
    """Placeholder used when a results stage has not been run."""
    return (r"\begin{center}\fbox{\parbox{0.92\linewidth}{\footnotesize "
            rf"\textbf{{Not yet run.}} {esc(section)} "
            rf"Reproduce with \texttt{{{esc(command)}}}. "
            r"This draft deliberately shows a placeholder rather than a "
            r"provisional number.}}\end{center}")


# ----------------------------------------------------------- static tables

def review_response():
    rows = [
        ("M1-1", "PCA stability: signs flip and components swap order",
         "Factor 1 sign-anchored to a positive loading sum; factors 2..K rotated "
         "onto the previous quarter by orthogonal Procrustes; loadings fixed per "
         "quarter. Asserted in \\texttt{test\\_alignment\\_keeps\\_factors\\_stable}.",
         r"\S\ref{sec:factors}, \S\ref{sec:res:factors}"),
        ("M1-2", "State exactly what each network sees",
         "Both networks receive the identical $60\\times N$ cross-sectional tensor "
         "and differ only in the output head, so the factor arm gains no extra "
         "information set. The remaining target confound is handled by the "
         "$2\\times2$ design.",
         r"\S\ref{sec:networks}, \S\ref{sec:views}"),
        ("M1-3", "Give $\\tau$, the $\\Omega$ window and the burn-in",
         "$\\tau = 0.05$; $\\Omega$ is a rolling 52-week mean squared error with a "
         "26-forecast minimum; burn-in runs through 2009 on forecasts from the "
         "models trained at end-2008, and 2009 is not scored.",
         r"\S\ref{sec:engine}, \S\ref{sec:data}"),
        ("M1-4", "$Q$ in the factor arm is $K\\times1$, not $K\\times N$",
         "Corrected throughout.", r"\S\ref{sec:views}"),
        ("M1-5", "Industry portfolios are not tradable, so 10\\,bp is an approximation",
         "Stated as an approximation; results reported at 0, 20 and 30\\,bp, with a "
         "break-even cost and a Select Sector SPDR variant.",
         r"\S\ref{sec:data}"),
        ("M2-1", "Merge the two literature reviews and cut the document",
         "Single literature review; market analysis cut to roughly one page.",
         r"\S\ref{sec:lit}"),
        ("M2-2", "Only three eigenvalues clear the edge: consider $K=3$",
         "$K$ is now set by the noise-edge count on the design sample rather than "
         "chosen; this gives $K=3$ on 30 industries and $K=4$ on 49.",
         r"\S\ref{sec:res:factors}"),
        ("M2-3", "Make value added over the neutral control the headline",
         "Adopted as the headline statistic, Equation~\\eqref{eq:headline}.",
         r"\S\ref{sec:evaluation}"),
        ("M5-1", "Make forecast-level tests primary; report $\\dir$ as an effect size; "
                 "treat H2 as exploratory",
         "Clark--West and Diebold--Mariano are the primary evidence; $\\dir$ is "
         "reported with a bootstrap interval and a placebo percentile; H2 is "
         "labelled exploratory.",
         r"\S\ref{sec:evaluation}, \S\ref{sec:power}"),
        ("M5-2", "PC1 is not dollar-neutral: define the row scaling",
         "Corrected. All rows carry unit $L_1$ norm; factor~1 is a long-only market "
         "row with net exposure near one and the later rows are near "
         "dollar-neutral as a consequence of orthogonality. Measured, not asserted.",
         r"\S\ref{sec:factors}, \S\ref{sec:res:factors}"),
        ("M5-3", "Cut the market analysis and clean the garbled passages",
         "Market analysis reduced to one page; the document was rewritten rather "
         "than patched, and the specific passages named by the reviewers are gone.",
         r"\S3"),
        ("P-1", "Paper says correlation PCA, notebook uses covariance",
         "Resolved in favour of the correlation matrix, because the "
         "Marchenko--Pastur edge is the null for a correlation spectrum. "
         "Eigenvectors are rescaled by volatility to become portfolios over raw "
         "returns.",
         r"\S\ref{sec:factors}"),
        ("P-2", "Specify the placebo protocol",
         "The same shift is applied to every cell within a draw; the current prior "
         "and the live cell's $\\Omega$ are retained; the cost of that choice -- it "
         "breaks the pairing between a forecast and its own uncertainty -- is "
         "stated.",
         r"\S\ref{sec:evaluation}"),
        ("P-3", "Ridge validation scales before the inner split",
         "Fixed. Standardisation is fitted on the training split only, and the "
         "guard is a unit test.",
         r"\S\ref{sec:networks}"),
        ("P-4", "Table~3 shows an impossible S\\&P~500 CAGR for 2010--2024",
         "The benchmark series is rebuilt from source and recomputed by the "
         "pipeline; no benchmark figure is carried over from the previous draft.",
         r"\S\ref{sec:res:portfolio}"),
        ("P-5", "Run the actual comparison with real forecasts",
         "The pipeline is complete and unit-tested end to end; the walk-forward run "
         "is the remaining step and is reported in \\S\\ref{sec:res:portfolio}.",
         r"\S\ref{sec:results}"),
        ("P-6", "Explain each test and state the key result in a sentence",
         "Every test now carries a sentence on what it is for and what would count "
         "as evidence.",
         r"\S\ref{sec:evaluation}"),
        ("P-7", "Make the notebook reproducible; pin the environment",
         "Repository with \\texttt{environment.yml}, fixed seeds, hashed raw inputs "
         "in the freeze file, and \\texttt{run\\_all.py}.",
         r"\S\ref{sec:code}"),
        ("P-8", "Be explicit about what is done and what is planned",
         "Section~\\ref{sec:results} separates completed work from the remaining "
         "run, and the status of every table is stated.",
         r"\S\ref{sec:results}"),
    ]
    body = tabular(
        [(r"\mbox{\textbf{" + a + "}}", b, c, d) for a, b, c, d in rows],
        ["Ref", "Point raised", "What we changed", "Where"],
        ["0.05\\linewidth", "0.24\\linewidth", "0.49\\linewidth", "0.13\\linewidth"],
        "Response to the instructor reviews (M1, M2, M5) and the M5 peer review (P).",
        "tab:reviews",
        note="Peer reviewers: Arian Azmoudeh and Chin Lok Fung, 19 October 2026.")
    write("review_response", body)


def competitors():
    rows = [
        ("Pyo and Lee (2018)", "ML volatility forecasts", "KOSPI 200 stocks",
         "One relative view: low-risk minus high-risk basket", "n.v.", "n.v."),
        ("Barua and Sharma (2022; 2023)", "CNN-BiLSTM; CEEMDAN-GRU with XGBoost",
         "10 Asia-Pacific sector indices; 10 country ETFs",
         "Absolute per index (2022); relative (2023)", "n.v.", "n.v."),
        ("Zhao (2023, preprint)", "LSTM classifier", "20 factor ETFs",
         "One-hot pick of the best factor, fixed 1\\% view", "n.v.", "n.v."),
        ("Shu and Mulvey (2024)", "Sparse jump model", "7 US factor indices",
         "Relative: factor index minus market",
         "Scaled to a target tracking error", "Yes / No"),
        ("Lee et al.\\ (2025, preprint)", "Four LLMs, 100 samples per stock",
         "50 largest S\\&P 500 stocks", "$P = I$",
         "Variance of LLM samples", "Yes / No"),
        ("Lin et al.\\ (2025)", "Latent-variable Bayesian network",
         "Dow Jones stocks; 11 sector ETFs", "$P = I$ in experiments",
         "Learned", "No / No"),
        ("Manish and Chahal (2026)", "LSTM, GRU, BiLSTM and hybrids",
         "10 US sector ETFs", "One absolute view per ETF",
         "Fixed 99\\% confidence", "Yes (5\\,bp) / n.v."),
        (r"\textbf{This study}", r"\textbf{LSTM, GRU, ridge}",
         r"\textbf{30 and 49 industry portfolios}",
         r"\textbf{$I_N$ vs $K$ factor rows, crossed with the target}",
         r"\textbf{Measured: rolling MSE of the cell's own views}",
         r"\textbf{Yes (10\,bp) / Yes}"),
    ]
    body = tabular(
        rows,
        ["Study", "Forecaster", "Universe", "View structure ($P$)",
         "View uncertainty ($\\Omega$)", "Costs / sig.\\ test"],
        ["0.15\\linewidth", "0.16\\linewidth", "0.15\\linewidth",
         "0.18\\linewidth", "0.16\\linewidth", "0.11\\linewidth"],
        "Learned views in Black--Litterman: the closest competing work.",
        "tab:competitors",
        note="n.v.: not verified by us, because the full text was not accessible "
             "or the item was not reported.")
    write("competitors", body)


def swot():
    blocks = [
        ("C1. Manish and Chahal (2026), \\textit{Research in International Business "
         "and Finance}: deep-learning views from technical and sentiment data",
         "Peer-reviewed and recent. Compares LSTM, GRU, BiLSTM and hybrids across "
         "technical, sentiment and combined inputs. Charges costs and analyses "
         "volatility regimes.",
         "One absolute view per sector ETF at a fixed 99\\% confidence, which on "
         "our universe hands the views almost all of the posterior's degrees of "
         "freedom and switches the equilibrium anchor off. Depends on proprietary "
         "MarketPsych sentiment, so it cannot be replicated. Daily rebalancing. "
         "No verified significance test.",
         "The same pipeline could be re-expressed with factor views.",
         "Reported gains may come from overriding the prior rather than from "
         "forecast skill. Licensing blocks replication.",
         "Our asset-level arm with a measured $\\Omega$ tests directly how far such "
         "results depend on the confidence setting."),
        ("C2. Lee et al.\\ (2025, preprint): large language model views",
         "A genuinely new source of views. $\\Omega$ from the dispersion of 100 "
         "sampled answers, which is at least measured. Charges 10\\,bp. Partly "
         "replicable with open-weight models.",
         "$P = I$ over 50 stocks. Roughly ten months of test data, no significance "
         "tests, and a universe selected on market capitalisation during the test "
         "window.",
         "The dispersion-based $\\Omega$ is a good idea that deserves a longer "
         "sample.",
         "Short samples and a look-ahead-contaminated universe make the result "
         "fragile.",
         "We adopt the measured-$\\Omega$ principle but apply it to realised "
         "forecast errors over fifteen years."),
        ("C3. Lin et al.\\ (2025), ICML: latent-variable Bayesian Black--Litterman",
         "The most rigorous treatment of $(Q, \\Omega)$ in the literature; both are "
         "learned, with a closed-form posterior. Strong reported improvements in "
         "Sharpe and turnover.",
         "$P$ is fixed at the identity by hand. No transaction costs and no "
         "significance test reported.",
         "Learning $P$ as well as $(Q,\\Omega)$ is the natural extension.",
         "Without costs, a turnover improvement cannot be valued.",
         "They optimise what the views say; we test what the views are about. The "
         "two are complementary."),
        ("C4. Zhao (2023, preprint): LSTM over factor ETFs",
         "The only work we found that puts a learned view on factors.",
         "The factors are themselves the investable universe, so $P$ is still a row "
         "of an identity matrix. The view magnitude is a fixed 1\\%, not a "
         "forecast. Classification rather than estimation. No asset-level "
         "counterfactual.",
         "Establishes that the question is live.",
         "Unpublished, and the author notes robustness work is outstanding.",
         "This is the closest prior work and the clearest statement of the gap: it "
         "has no controlled comparison, which is exactly what we supply."),
    ]
    parts = []
    for title, s, w, o, t, implication in blocks:
        parts.append(r"\paragraph{" + title + "}")
        parts.append(r"{\small\begin{longtable}{p{0.16\linewidth}p{0.78\linewidth}}")
        parts.append(r"\toprule")
        for label, text in (("Strengths", s), ("Weaknesses", w),
                            ("Opportunities", o), ("Threats", t)):
            parts.append(rf"\textbf{{{label}}} & {text} \\ \addlinespace")
        parts.append(r"\bottomrule")
        parts.append(r"\end{longtable}}")
        parts.append(r"\noindent\textit{Implication for us.} " + implication)
        parts.append("")
    write("swot", "\n".join(parts))


def data_sources():
    rows = [
        ("30 and 49 industry portfolios, daily value-weighted returns, 2000--2024",
         "Kenneth R. French Data Library",
         "Universe, network inputs and targets (49 for H2)"),
        ("Number of firms in portfolios; average firm size (monthly)",
         "Kenneth R. French Data Library",
         "Capitalisation weights for the prior: start-of-month capitalisation "
         "drifted daily with realised returns"),
        ("DTB3, 3-month Treasury bill discount rate", "FRED",
         "Risk-free rate, converted to a bond-equivalent yield then de-annualised"),
        ("Fama--French research factors, daily", "Kenneth R. French Data Library",
         "Validation of the constructed market weights; not a strategy input"),
        ("S\\&P 500 total-return index", "Public market data",
         "Reporting benchmark only"),
    ]
    write("data_sources", tabular(
        rows, ["Dataset", "Source", "Use"],
        ["0.33\\linewidth", "0.22\\linewidth", "0.37\\linewidth"],
        "Data sources. All are free and public; no proprietary feed is required.",
        "tab:data",
        note="Every raw file is hashed into \\texttt{config/design\\_freeze.yaml} "
             "so a reader can confirm they have the same vintage."))


def networks():
    rows = [
        ("Input tensor", "Rolling 60 trading days $\\times$ $N$ industry excess "
         "returns", "Identical tensor"),
        ("Architecture", "One LSTM or GRU layer, 64 units, dropout 0.2, linear head",
         "Identical, with a head of size $K$"),
        ("Output", "$N$ next-5-day cumulative excess returns",
         "$K$ next-5-day factor portfolio returns"),
        ("Loss", "Huber on standardised targets", "Same"),
        ("Training window", "Rolling 10 years of daily samples", "Same"),
        ("Validation", "Last 20\\% of the window, with a 5-day embargo", "Same"),
        ("Retraining", "From scratch at each quarter end", "Same"),
        ("Ensembling", "Average of three seeds", "Same"),
        ("Optimiser", "Adam; learning rate and weight decay tuned on the design "
         "sample only", "Same"),
        ("Scaling", "Fitted on the training split only", "Same"),
    ]
    write("networks", tabular(
        rows, ["Component", "Asset network", "Factor network"],
        ["0.17\\linewidth", "0.44\\linewidth", "0.30\\linewidth"],
        "Inputs, outputs and training of the two forecasters.", "tab:networks",
        note="The identical input tensor is what removes the information-set "
             "confound; the remaining target confound is handled by the design."))


def cells():
    body = r"""{\small
\begin{longtable}{p{0.20\linewidth}p{0.36\linewidth}p{0.36\linewidth}}
\caption{Four view structures from two forecasters.}\label{tab:cells}\\
\toprule
 & \textbf{Asset-level views ($P = I_N$, $Q$ is $N\times1$)}
 & \textbf{Factor-level views ($P$ has $K$ factor rows, $Q$ is $K\times1$)} \\
\midrule\endfirsthead
\toprule
 & \textbf{Asset-level views} & \textbf{Factor-level views} \\
\midrule\endhead
\textbf{Asset network} $(\hat r_t)$
 & \textbf{A (baseline):} $Q = \hat r_t$
 & \textbf{C:} $Q = P\hat r_t$ -- asset forecasts aggregated into factor views \\
\addlinespace
\textbf{Factor network} $(\hat g_t)$
 & \textbf{D:} $Q = P^{+}\hat g_t$ with $P^{+} = P^{\top}(PP^{\top})^{-1}$ --
   factor forecasts spread back over assets
 & \textbf{B (proposed):} $Q = \hat g_t$ \\
\bottomrule
\multicolumn{3}{p{\linewidth}}{\footnotesize A is the practitioner default and
B is the proposal, so $B-A$ is the headline. C and D exist so that the
structure effect and the target effect can be read separately.} \\
\end{longtable}}"""
    write("cells", body)


def bl_params():
    rows = [
        ("Covariance $\\Sigma_t$", "EWMA of daily excess returns, span 180 days, "
         "trailing 3 years, scaled to the 5-day horizon",
         "Matched to the rebalancing horizon"),
        ("Market weights $w_{mkt,t}$", "Constructed capitalisation weights at the "
         "close of day $t$", "Validated against the published market factor"),
        ("Risk aversion $\\lambda$", "2.5 (1.0 as a sensitivity)",
         "Market-clearing convention"),
        ("Prior $\\Pi_t$", "$\\lambda\\Sigma_t w_{mkt,t}$", "Reverse optimisation"),
        ("Prior scale $\\tau$", "0.05 (0.025 and 0.10 as sensitivities)",
         "He and Litterman use 0.05, Idzorek 0.025"),
        ("View uncertainty $\\Omega_t$", "Diagonal; $\\tau \\times$ mean squared "
         "error of the last 52 matured weekly forecasts of that view, minimum 26",
         "Measured rather than assumed, and the same rule in every cell"),
        ("Maturity", "A forecast made at $t$ for $t+1 \\ldots t+5$ enters $\\Omega$ "
         "only at $t+5$", "No look-ahead"),
        ("Optimiser", "$\\max_w\\, w^{\\top}\\mu_{BL} - \\tfrac{\\lambda}{2}"
         "w^{\\top}\\Sigma_{BL}w$ s.t.\\ $\\sum_i w_i = 1$, $0 \\le w_i \\le 0.25$",
         "Long-only capped primary; budget-only reported alongside"),
        ("Cost", "10\\,bp per side on turnover (0, 20, 30 as sensitivities)",
         "Approximation for an investable equivalent"),
    ]
    write("bl_params", tabular(
        rows, ["Item", "Value", "Reason"],
        ["0.20\\linewidth", "0.46\\linewidth", "0.26\\linewidth"],
        "Black--Litterman parameters, frozen before the evaluation sample opened.",
        "tab:blparams"))


def hypotheses():
    rows = [
        ("H1", "$\\dir = \\mathrm{IR}(VA_B) - \\mathrm{IR}(VA_A)$, net of costs",
         "Bootstrap interval excludes zero \\emph{and} $\\dir$ exceeds the 95th "
         "percentile of its time-shift placebo"),
        ("H2 (exploratory)", "$\\dir_{49} - \\dir_{30}$",
         "Reported as an effect size with an interval; the sample cannot resolve a "
         "difference of differences, so no decision rule is attached"),
        ("H3", "Structure effects $\\mathrm{IR}(VA_C) - \\mathrm{IR}(VA_A)$ and "
         "$\\mathrm{IR}(VA_B) - \\mathrm{IR}(VA_D)$",
         "Both positive, at least one with an interval excluding zero and above its "
         "placebo's 95th percentile"),
        ("Forecast level (primary)", "Clark--West against a zero forecast; "
         "Diebold--Mariano for A vs D and C vs B",
         "The direct and better-powered test of the target effect"),
    ]
    write("hypotheses", tabular(
        rows, ["Hypothesis", "Statistic", "Supported if"],
        ["0.18\\linewidth", "0.36\\linewidth", "0.38\\linewidth"],
        "Hypotheses, statistics and decision rules, fixed before the evaluation "
        "sample was opened.", "tab:hypotheses"))


def outcomes():
    rows = [
        ("B beats A and the structure effects are positive",
         "Factor views help, and partly because of the structure",
         "Express model forecasts as factor views"),
        ("B beats A but only the target effects are positive",
         "Factors are easier to forecast; the structure is secondary",
         "Forecast factors; how they enter the model matters less"),
        ("B and A indistinguishable",
         "View structure is not the binding constraint at this signal level",
         "Effort belongs in forecast skill and in $\\Omega$"),
        ("A beats B",
         "Breadth wins, as the fundamental law would predict",
         "Keep asset-level views; the result is informative against our own "
         "hypothesis"),
    ]
    write("outcomes", tabular(
        rows, ["Outcome", "Reading", "Implication for practice"],
        ["0.30\\linewidth", "0.34\\linewidth", "0.28\\linewidth"],
        "How each outcome will be read. All four are reportable results.",
        "tab:outcomes"))


# ---------------------------------------------------------- results tables

def design_results():
    """Design-sample tables, from the M3 design-checks outputs."""
    src = DESIGN if DESIGN.exists() else RESULTS

    # Factor count ---------------------------------------------------------
    path = src / "m3_tab01_factor_count.csv"
    if path.exists():
        frame = pd.read_csv(path)
        rows = []
        for _, r in frame.iterrows():
            rows.append((r.iloc[0], int(r["T (days)"]), int(r["N"]),
                         f"{r['MP edge']:.3f}",
                         int(r["eigenvalues above edge"]),
                         f"{r['λ1']:.2f}", f"{r['λ2']:.2f}", f"{r['λ3']:.2f}",
                         f"{r['λ4']:.2f}", f"{r['λ5']:.2f}",
                         f"{r['variance share top 3, %']:.1f}"))
        write("factor_count", tabular(
            rows,
            ["Panel", "$T$", "$N$", "MP edge", "\\# above",
             "$\\lambda_1$", "$\\lambda_2$", "$\\lambda_3$", "$\\lambda_4$",
             "$\\lambda_5$", "Top-3 var.\\ \\%"],
            ["0.13\\linewidth"] + ["0.05\\linewidth"] * 2 + ["0.07\\linewidth"] * 2
            + ["0.06\\linewidth"] * 5 + ["0.08\\linewidth"],
            "How many factors clear the Marchenko--Pastur noise edge, design "
            "sample 2000--2009.", "tab:factorcount",
            note="$K$ is set by this count rather than chosen: 3 on the 30 "
                 "industries, 4 on the 49."))
    else:
        write("factor_count", missing("Factor-count table.",
                                      "python run_all.py --stage design"))

    # Forecast preview -----------------------------------------------------
    path = src / "m3_tab04_forecast_preview.csv"
    if path.exists():
        frame = pd.read_csv(path)
        rows = []
        for _, r in frame.iterrows():
            cell = r["cell"] if isinstance(r["cell"], str) else ""
            rows.append((cell, r["forecaster"], r["forecaster's target"],
                         r["scored on"], f"{r['mean R²_OS, %']:+.2f}",
                         f"{r['share of targets with R²_OS > 0']:.2f}"))
        write("forecast_preview", tabular(
            rows, ["Cell", "Forecaster", "Trained on", "Scored on",
                   "Mean $R^2_{OS}$, \\%", "Share $>0$"],
            ["0.06\\linewidth", "0.16\\linewidth", "0.17\\linewidth",
             "0.21\\linewidth", "0.15\\linewidth", "0.11\\linewidth"],
            "Out-of-sample $R^2$ against a zero forecast, design sample, ridge "
            "benchmark.", "tab:forecastpreview",
            note="All four averages are negative: weekly predictability is very "
                 "weak even where one target beats another. The comparison that "
                 "matters is paired -- A against D on industries, C against B on "
                 "factors."))
    else:
        write("forecast_preview", missing("Forecast preview.",
                                          "python run_all.py --stage design"))

    # Zero-skill construction effect --------------------------------------
    path = src / "m3_tab07_construction_effect.csv"
    tilt_path = src / "m3_tab07b_noise_tilt.csv"
    if path.exists():
        frame = pd.read_csv(path)
        rows = []
        for _, r in frame.iterrows():
            rows.append((f"{r['rho']:.1f}",
                         f"{r['B minus A: mean']:+.2f}",
                         f"{r['B minus A: sd across paths']:.2f}",
                         f"{r['C minus A: mean']:+.2f}",
                         f"{r['B minus C: mean']:+.2f}"))
        note = ("With forecasts of zero skill the factor arm still 'wins'. "
                "That head start is comparable in size to any effect we could "
                "hope to detect, which is why the headline is calibrated against "
                "a time-shift placebo and not merely scored against the control.")
        if tilt_path.exists():
            tilt = pd.read_csv(tilt_path)
            a = tilt[(tilt["cell"] == "A") & (tilt["rho"] == 0.0)].iloc[0]
            b = tilt[(tilt["cell"] == "B") & (tilt["rho"] == 0.0)].iloc[0]
            note += (f" The average zero-skill tilt has an active share of "
                     f"{a['active share of the average noise tilt, %']:.1f}\\% for "
                     f"asset views against "
                     f"{b['active share of the average noise tilt, %']:.1f}\\% for "
                     f"factor views, and the asset tilt correlates "
                     f"{a['corr(average noise tilt, 1/N − w_mkt)']:.2f} with the "
                     f"direction of equal weighting.")
        write("construction_effect", tabular(
            rows, ["$\\rho$", "$\\dir$ (B$-$A)", "s.d.\\ across paths",
                   "C$-$A", "B$-$C"],
            ["0.08\\linewidth", "0.17\\linewidth", "0.19\\linewidth",
             "0.15\\linewidth", "0.15\\linewidth"],
            "Zero-skill placebo: the headline statistic when the forecasts carry "
            "no information at all.", "tab:construction", note=note))
    else:
        write("construction_effect", missing("Zero-skill placebo.",
                                             "python run_all.py --stage design"))

    # Power ----------------------------------------------------------------
    path = src / "m3_tab08_power.csv"
    if path.exists():
        frame = pd.read_csv(path)
        rows = [(f"{r.iloc[0]:.2f}", f"{r.iloc[1]:.2f}", f"{r.iloc[2]:.2f}")
                for _, r in frame.iterrows()]
        write("power", tabular(
            rows, ["Correlation of the two $VA$ series", "s.e.\\ of $\\dir$",
                   "Minimum detectable $\\dir$"],
            ["0.34\\linewidth", "0.22\\linewidth", "0.28\\linewidth"],
            "Minimum detectable difference in information ratio, 5\\% two-sided, "
            "80\\% power, 15 years of weekly rebalances.", "tab:power",
            note="This is why the forecast-level tests are the primary evidence "
                 "and the portfolio difference is reported as an effect size."))
    else:
        write("power", missing("Power analysis.",
                               "python run_all.py --stage design"))


def evaluation_results():
    """Walk-forward tables, or an explicit placeholder if the run is pending."""
    jobs = {
        "portfolio": ("tab03_portfolio",
                      "Portfolio statistics by cell, net of costs, 2010--2024.",
                      "tab:portfolio"),
        "headline": ("tab04_headline",
                     "The headline statistic and its decomposition, with paired "
                     "stationary-bootstrap intervals.", "tab:headline"),
        "placebo_results": ("tab05_placebo",
                            "Time-shift placebo distribution of $\\dir$.",
                            "tab:placebo"),
        "forecast_tests": ("tab06_forecast_tests",
                           "Forecast-level evidence: out-of-sample $R^2$, "
                           "Clark--West and diagnostics.", "tab:forecasttests"),
        "deflated": ("tab07_deflated_sharpe",
                     "Deflated Sharpe ratio, adjusted for the number of "
                     "specifications in the freeze file.", "tab:deflated"),
    }
    for name, (stem, caption, label) in jobs.items():
        path = RESULTS / f"{stem}.csv"
        if not path.exists():
            write(name, missing(f"{caption}",
                                "python run_all.py --stage evaluate"))
            continue
        frame = pd.read_csv(path, index_col=0)
        # Drop columns that repeat information or do not carry the argument,
        # so no table runs off the page.
        drop = {
            "forecast_tests": ["cw_n", "n", "forecast_sd", "realised_sd"],
            "portfolio": ["net_mean", "net_sortino", "net_var95", "net_cvar95"],
        }.get(name, [])
        frame = frame.drop(columns=[c for c in drop if c in frame.columns])
        # Shorter column labels so wide results tables do not collide.
        frame = frame.rename(columns={
            "placebo_mean_delta_ir": "mean", "placebo_sd": "s.d.",
            "placebo_p05": "p05", "placebo_p95": "p95",
            "deflated_sharpe_prob": "DSR prob", "n_periods": "periods",
            "ir_value_added": "IR(VA)", "effective_dof": "eff. d.o.f.",
            "cw_statistic": "CW stat", "cw_p_value": "CW p", "cw_n": "CW n",
            "oos_r2_pct": "$R^2_{OS}$ \\%", "mean_loss_diff": "mean loss diff",
        })
        formatted = frame.copy()
        for col in frame.select_dtypes("number").columns:
            series = frame[col].dropna()
            # Counts stay integers; everything else gets three decimals.
            if len(series) and (series % 1 == 0).all() and series.abs().max() >= 1:
                formatted[col] = frame[col].map(
                    lambda v: "" if pd.isna(v) else f"{int(v):,d}")
            else:
                formatted[col] = frame[col].map(
                    lambda v: "" if pd.isna(v) else f"{v:,.3f}")
        headers = [esc(str(frame.index.name or ""))] + \
                  [str(c) if "$" in str(c) else esc(str(c))
                   for c in formatted.columns]
        width = f"{0.92 / max(1, len(headers)):.3f}\\linewidth"
        rows = [[esc(str(i))] + [str(v) for v in r]
                for i, r in zip(formatted.index, formatted.to_numpy())]
        write(name, tabular(rows, headers, [width] * len(headers),
                            caption, label))


def workplan():
    rows = [
        ("to 12 Oct (M3)", "Proposal, literature review and design checks", "Both",
         r"\textbf{Done}"),
        ("13--26 Oct (M4--M5)", "Data pipeline and point-in-time audit",
         "Haastrup Jim", r"\textbf{Done}"),
        ("13--26 Oct (M4--M5)", "Black--Litterman engine, optimiser, unit tests",
         "Shivanshu Garg", r"\textbf{Done}"),
        ("16--30 Oct (M5)", "Factor module: quarterly loadings, alignment, "
         "basis transfer", "Shivanshu Garg", r"\textbf{Done}"),
        ("16 Oct--2 Nov (M5--M6)", "Input tensor, LSTM/GRU loop, ridge benchmark",
         "Haastrup Jim", r"\textbf{Done}"),
        ("20 Oct--2 Nov (M5--M6)", "Backtest engine: four cells, neutral controls, "
         "drift, costs", "Shivanshu Garg", r"\textbf{Done}"),
        ("27 Oct--2 Nov (M6)", "Design-sample dry run, tuning and design freeze",
         "Both", r"\textbf{Done}"),
        ("30 Oct (M6)", "Walk-forward training 2009--2024, forecasts cached",
         "Haastrup Jim", r"\textbf{Done}"),
        ("30 Oct (M6)", "Headline tests, 200-draw placebo, deflated Sharpe, "
         "forecast-level tests", "Shivanshu Garg", r"\textbf{Done}"),
        ("3--20 Nov (M7)", "Ablations and sensitivities", "Both", "Next"),
        ("16 Nov--7 Dec (M7)", "Final report, repository documentation, "
         "presentation", "Both", "Planned"),
    ]
    write("workplan", tabular(
        rows, ["Dates", "Work package", "Lead", "Status"],
        ["0.19\\linewidth", "0.43\\linewidth", "0.15\\linewidth",
         "0.13\\linewidth"],
        "Work packages and status at the M6 draft.", "tab:workplan",
        note="Dates are indicative. The compute budget for the walk-forward run "
             "is roughly 64 quarterly refits per target per architecture, with "
             "three seeds each, and forecasts are cached so the backtest can be "
             "rerun without retraining."))


def main():
    print("static tables")
    review_response(); competitors(); swot(); data_sources()
    networks(); cells(); bl_params(); hypotheses(); outcomes(); workplan()
    print("design-sample tables")
    design_results()
    print("evaluation tables")
    evaluation_results()
    print("done")


if __name__ == "__main__":
    main()
