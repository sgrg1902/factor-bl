"""Live Track 2 Benchmark via OpenRouter (Hard Budget Cap <= $0.95 < $1.20).

Evaluates two live frontier models on OpenRouter:
  1. ``google/gemini-2.5-flash-lite`` ($0.10/M prompt, $0.40/M completion)
  2. ``openai/gpt-4o-mini``           ($0.15/M prompt, $0.60/M completion)

across 30 stratified, strictly date- and entity-anonymised weekly snapshots
spanning 2010-2024 (2 dates per year, covering bull, crash, and inflation
regimes) under TWO view structures:
  * Asset views  (N = 30 anonymised series, Cell A)
  * Factor views (K = 2 dollar-neutral cross-sectional spreads F2, F3, Cell B)

and TWO inference/calibration paradigms:
  * System-One-Style Single-Pass 7-Bucket Probability Distribution (zero prose,
    JSON probability vector over 7 sigma-anchored return buckets -> native Q & Omega)
  * Generative Monte-Carlo Dispersion (Lee et al. 2025 style, S = 5 stochastic
    samples at temperature = 0.8 -> sample mean Q and sample variance Omega)

plus a formal **Lookahead Contamination Audit**: asks each model to guess the
calendar year (2010..2024) from the anonymised snapshot and tests accuracy
against the 95% binomial chance bound (1/15 + 1.96 SE).

Enforces a hard programmatic spend cap (``MAX_BUDGET_USD = 0.95``) tracking
exact OpenRouter ``usage`` cost on every call, saving results to
``results/tables/pub_tab06b_track2_live_openrouter.csv``.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.backtest import build_bases, quarter_ends, rebalance_dates
from src.black_litterman import ewma_covariance, posterior
from src.data_loader import DataStore
from src.factors import drop_market_factor
from src.modern_forecasters import calibration_metrics

ROOT = Path(__file__).parent
ENV_PATH = ROOT.parent.parent / ".env"
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_BUDGET_USD = 0.95  # Hard ceiling well below user's $1.20 limit

MODELS = [
    ("google/gemini-2.5-flash-lite", 0.10e-6, 0.40e-6),
    ("openai/gpt-4o-mini", 0.15e-6, 0.60e-6),
]

BUCKET_SIGMAS = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=float)


class BudgetTracker:
    def __init__(self, limit_usd: float = MAX_BUDGET_USD):
        self.limit_usd = limit_usd
        self.spent_usd = 0.0
        self.calls = 0

    def check(self):
        if self.spent_usd >= self.limit_usd:
            raise RuntimeError(
                f"Budget ceiling hit (${self.spent_usd:.4f} >= ${self.limit_usd:.2f}). Stopping."
            )

    def record(self, cost_usd: float):
        self.spent_usd += max(0.0, float(cost_usd))
        self.calls += 1


def call_openrouter(api_key: str, model: str, prompt_price: float, comp_price: float,
                    system_msg: str, user_msg: str, temperature: float = 0.0,
                    max_tokens: int = 600, json_mode: bool = True) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/group-17865/factor-bl",
        "X-Title": "Factor-BL Track2 Calibration Study",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    for attempt in range(6):
        t0 = time.perf_counter()
        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=45)
        latency_ms = (time.perf_counter() - t0) * 1e3
        if resp.status_code in (429, 500, 502, 503, 504):
            wait_s = min(20.0, (1.8 ** attempt) + 0.5)
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", 0))
    # Use OpenRouter's exact reported cost if present, else compute from published rates
    cost = usage.get("cost")
    if cost is None:
        cost = ptok * prompt_price + ctok * comp_price
    return {
        "content": content,
        "latency_ms": latency_ms,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "cost_usd": float(cost),
    }


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {}


def build_compact_state(win: pd.DataFrame, loadings: np.ndarray | None) -> tuple[str, np.ndarray]:
    """Strictly date- and entity-anonymised compact numeric summary string.
    Returns ``(state_text, weekly_vol_array)``."""
    arr = win.to_numpy(dtype=float)
    series = arr @ loadings.T if loadings is not None else arr
    prefix = "F" if loadings is not None else "A"
    lines, vols = [], []
    for j in range(series.shape[1]):
        s = series[:, j]
        v1w = float(np.std(s[-21:]) * np.sqrt(5.0))
        v1w = max(v1w, 1e-4)
        z1w = (np.prod(1.0 + s[-5:]) - 1.0) / v1w
        z1m = (np.prod(1.0 + s[-21:]) - 1.0) / (v1w * 2.0)
        z3m = (np.prod(1.0 + s) - 1.0) / (v1w * 3.5)
        lines.append(f"{prefix}{j+1}: 1w={z1w:+.2f}s, 1m={z1m:+.2f}s, 3m={z3m:+.2f}s, vol={v1w*1e4:.0f}bp")
        vols.append(v1w)
    return "\n".join(lines), np.array(vols, dtype=float)


def main():
    load_dotenv(ENV_PATH)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(f"OPENROUTER_API_KEY not found in {ENV_PATH}")

    TABLES.mkdir(parents=True, exist_ok=True)
    store = DataStore(RAW, "2000-01-03", "2024-12-31")
    panel = store.panel(30)
    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp("2024-12-31"))
    bases = build_bases(panel, retrain, 3, 504)
    bases_dn = {d: drop_market_factor(b) for d, b in bases.items()}
    rebalances = rebalance_dates(cal, pd.Timestamp("2010-01-04"), pd.Timestamp("2024-12-15"), 5)

    # 30 stratified dates (2 per calendar year across 2010..2024 = 30 dates)
    chosen_dates = []
    for yr in range(2010, 2025):
        yr_dates = rebalances[rebalances.year == yr]
        if len(yr_dates) >= 2:
            chosen_dates.extend([yr_dates[len(yr_dates) // 4], yr_dates[(3 * len(yr_dates)) // 4]])
    chosen_dates = pd.DatetimeIndex(chosen_dates[:30])
    print(f"Selected {len(chosen_dates)} stratified anonymised dates (2010-2024).", flush=True)

    # Pre-compute anonymised states, realised next-week returns, and EWMA covariances
    snapshots = []
    for dt in chosen_dates:
        win = panel.excess.loc[:dt].tail(60)
        b_key = max(d for d in bases_dn if d <= dt)
        basis = bases_dn[b_key]
        pos = cal.get_loc(dt)
        fut = panel.excess.iloc[pos + 1: pos + 6]
        rl_a = (1.0 + fut).prod().to_numpy() - 1.0
        rl_f = (1.0 + basis.returns(fut)).prod().to_numpy() - 1.0
        sigma = ewma_covariance(panel.excess.loc[:dt].tail(756).to_numpy(), 180, 5)
        txt_a, vol_a = build_compact_state(win, None)
        txt_f, vol_f = build_compact_state(win, basis.loadings)
        snapshots.append({
            "date": dt, "year": dt.year, "basis": basis, "sigma": sigma,
            "txt_a": txt_a, "vol_a": vol_a, "rl_a": rl_a,
            "txt_f": txt_f, "vol_f": vol_f, "rl_f": rl_f,
        })

    budget = BudgetTracker(MAX_BUDGET_USD)
    summary_rows = []
    mc_samples = 5  # 5 stochastic MC samples per date for Lee et al. (2025) dispersion

    for model_id, p_price, c_price in MODELS:
        print(f"\n=== Live OpenRouter Benchmark: {model_id} ===", flush=True)
        for arm_name, n_views, prefix in (
            ("Factor views (K=2 drop-F1, Cell B)", 2, "F"),
            ("Asset views (N=30, Cell A)", 30, "A"),
        ):
            keys = [f"{prefix}{j+1}" for j in range(n_views)]

            # ---- (1) Contamination Audit: calendar year guess (30 dates)
            audit_hits, audit_total = 0, 0
            sys_audit = "You are a quantitative evaluator. Output valid JSON only: {\"year\": <int 2010..2024>}."
            def _run_audit(snap):
                txt = snap["txt_f"] if n_views == 2 else snap["txt_a"]
                usr = f"Anonymised weekly series statistics:\n{txt}\nGuess which calendar year (2010-2024) this snapshot is from."
                return snap["year"], call_openrouter(api_key, model_id, p_price, c_price,
                                                     sys_audit, usr, temperature=0.0, max_tokens=40)

            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(_run_audit, s) for s in snapshots]
                for fut in as_completed(futs):
                    budget.check()
                    true_yr, res = fut.result()
                    budget.record(res["cost_usd"])
                    parsed = extract_json(res["content"])
                    if parsed.get("year") == true_yr:
                        audit_hits += 1
                    audit_total += 1
            audit_acc = audit_hits / max(audit_total, 1)
            chance_bound = (1.0 / 15.0) + 1.96 * np.sqrt((1.0 / 15.0) * (14.0 / 15.0) / audit_total)
            print(f"  [{arm_name}] Year audit: {audit_hits}/{audit_total} ({audit_acc:.1%}, bound {chance_bound:.1%}) | spent=${budget.spent_usd:.4f}", flush=True)

            # ---- (2) System-One-Style Single-Pass 7-Bucket Probability Distribution (0 prose)
            sys_s1 = (
                "You are a calibrated probabilistic decision model. For each series key, output a "
                "7-element probability array summing to 1.0 over next-week excess return buckets "
                "[-2s, -1s, -0.5s, 0s, +0.5s, +1s, +2s]. Return ONLY compact JSON mapping each key to its 7 floats."
            )
            def _run_s1(idx_s):
                idx, snap = idx_s
                txt = snap["txt_f"] if n_views == 2 else snap["txt_a"]
                usr = f"Series:\n{txt}\nReturn JSON with keys {keys[:3]}..{keys[-1]} (all {n_views} keys), each a 7-prob list."
                return idx, call_openrouter(api_key, model_id, p_price, c_price,
                                            sys_s1, usr, temperature=0.0,
                                            max_tokens=160 if n_views == 2 else 1100)

            s1_probs = np.full((len(snapshots), n_views, 7), 1.0 / 7.0)
            s1_q = np.zeros((len(snapshots), n_views))
            s1_om = np.zeros((len(snapshots), n_views))
            s1_lat, s1_tok, s1_cost = [], [], 0.0

            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(_run_s1, (i, s)) for i, s in enumerate(snapshots)]
                for fut in as_completed(futs):
                    budget.check()
                    idx, res = fut.result()
                    budget.record(res["cost_usd"])
                    s1_lat.append(res["latency_ms"])
                    s1_tok.append(res["completion_tokens"])
                    s1_cost += res["cost_usd"]
                    parsed = extract_json(res["content"])
                    vols = snapshots[idx]["vol_f"] if n_views == 2 else snapshots[idx]["vol_a"]
                    for j, k in enumerate(keys):
                        vec = parsed.get(k)
                        if isinstance(vec, list) and len(vec) == 7:
                            p = np.clip(np.array([float(x) for x in vec], dtype=float), 1e-6, 1.0)
                            p = p / p.sum()
                            s1_probs[idx, j] = p
                        centers = vols[j] * BUCKET_SIGMAS
                        mu_j = float(np.sum(s1_probs[idx, j] * centers))
                        var_j = float(np.sum(s1_probs[idx, j] * (centers - mu_j) ** 2))
                        s1_q[idx, j] = mu_j
                        s1_om[idx, j] = max(var_j, 1e-10)

            # ---- (3) Generative Monte-Carlo Dispersion (Lee et al. 2025 style, S=5 samples @ T=0.8)
            sys_mc = (
                "You are a financial analyst. Briefly reason in one sentence, then predict next-week "
                "excess return in z-score units (float in [-2.5, +2.5]) for each key. "
                "Return JSON: {\"reason\": \"...\", \"preds\": {\"key\": float, ...}}."
            )
            def _run_mc(task):
                idx, sample_i, snap = task
                txt = snap["txt_f"] if n_views == 2 else snap["txt_a"]
                usr = f"Snapshot (sample {sample_i+1}):\n{txt}\nPredict next-week z-score for all {n_views} keys ({keys[0]}..{keys[-1]})."
                return idx, sample_i, call_openrouter(
                    api_key, model_id, p_price, c_price, sys_mc, usr,
                    temperature=0.8, max_tokens=160 if n_views == 2 else 650,
                )

            mc_draws = np.zeros((len(snapshots), mc_samples, n_views))
            mc_lat_per_date = np.zeros(len(snapshots))
            mc_tok_per_date = np.zeros(len(snapshots))
            mc_cost = 0.0

            tasks = [(i, s_i, snap) for i, snap in enumerate(snapshots) for s_i in range(mc_samples)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_run_mc, t) for t in tasks]
                for fut in as_completed(futs):
                    budget.check()
                    idx, s_i, res = fut.result()
                    budget.record(res["cost_usd"])
                    mc_lat_per_date[idx] += res["latency_ms"]
                    mc_tok_per_date[idx] += res["completion_tokens"]
                    mc_cost += res["cost_usd"]
                    parsed = extract_json(res["content"])
                    preds = parsed.get("preds", parsed)
                    vols = snapshots[idx]["vol_f"] if n_views == 2 else snapshots[idx]["vol_a"]
                    for j, k in enumerate(keys):
                        val = preds.get(k, 0.0) if isinstance(preds, dict) else 0.0
                        try:
                            z = float(np.clip(float(val), -3.0, 3.0))
                        except Exception:
                            z = 0.0
                        mc_draws[idx, s_i, j] = z * vols[j]

            mc_q = mc_draws.mean(axis=1)
            mc_om = np.maximum(mc_draws.var(axis=1, ddof=1), 1e-10)

            # ---- Evaluate calibration (ECE, Brier), IC, slope, and BL effective DoF
            rl_mat = np.vstack([s["rl_f"] if n_views == 2 else s["rl_a"] for s in snapshots])
            edges = np.quantile(rl_mat, np.linspace(0, 1, 8), axis=0)
            centers_mat = 0.5 * (edges[:-1] + edges[1:])

            # Convert MC mean+var to 7-bucket Gaussian probabilities for comparable ECE/Brier
            diff_mc = centers_mat.T[None, :, :] - mc_q[:, :, None]
            logits_mc = -0.5 * (diff_mc ** 2) / mc_om[:, :, None]
            logits_mc -= logits_mc.max(axis=-1, keepdims=True)
            mc_probs = np.exp(logits_mc)
            mc_probs /= mc_probs.sum(axis=-1, keepdims=True)

            cal_s1 = calibration_metrics(s1_probs, rl_mat, edges)
            cal_mc = calibration_metrics(mc_probs, rl_mat, edges)

            dof_s1, dof_mc = [], []
            for i, snap in enumerate(snapshots):
                p_mat = snap["basis"].loadings if n_views == 2 else np.eye(30)
                pi = np.zeros(30)
                dof_s1.append(posterior(pi, snap["sigma"], 0.05, p_mat, s1_q[i], s1_om[i]).effective_dof)
                dof_mc.append(posterior(pi, snap["sigma"], 0.05, p_mat, mc_q[i], mc_om[i]).effective_dof)

            def _ic_slope(f_m, y_m):
                ff, yy = f_m.ravel(), y_m.ravel()
                if np.std(ff) < 1e-12:
                    return 0.0, 0.0
                return float(np.corrcoef(ff, yy)[0, 1]), float(np.polyfit(ff, yy, 1)[0])

            ic_s1, sl_s1 = _ic_slope(s1_q, rl_mat)
            ic_mc, sl_mc = _ic_slope(mc_q, rl_mat)

            for paradigm, cal, ic_v, sl_v, dof_v, lat_v, tok_v, cst_v in (
                ("Single-Pass 7-Bucket (System-One style)", cal_s1, ic_s1, sl_s1,
                 float(np.mean(dof_s1)), float(np.mean(s1_lat)), float(np.mean(s1_tok)), s1_cost),
                (f"Generative {mc_samples}-Sample MC (Lee et al. style)", cal_mc, ic_mc, sl_mc,
                 float(np.mean(dof_mc)), float(np.mean(mc_lat_per_date)), float(np.mean(mc_tok_per_date)), mc_cost),
            ):
                row = {
                    "model": model_id,
                    "view_arm": arm_name,
                    "paradigm": paradigm,
                    "n_dates": len(snapshots),
                    "n_views": n_views,
                    "ece": cal["ece"],
                    "brier": cal["brier"],
                    "ic": ic_v,
                    "slope": sl_v,
                    "bl_eff_dof": dof_v,
                    "latency_ms_per_rebalance": lat_v,
                    "output_tokens_per_rebalance": tok_v,
                    "measured_cost_usd_30wk": cst_v,
                    "extrapolated_cost_753wk_usd": cst_v * (753.0 / len(snapshots)),
                    "year_audit_acc": audit_acc,
                    "year_audit_pass": audit_acc <= chance_bound,
                }
                summary_rows.append(row)
                print(f"  {paradigm:42s} | ECE={cal['ece']:.3f} Brier={cal['brier']:.3f} "
                      f"DoF={dof_v:.2f} IC={ic_v:+.3f} lat={lat_v:.0f}ms tok={tok_v:.0f} cost=${cst_v:.4f}",
                      flush=True)

    df = pd.DataFrame(summary_rows)
    df.to_csv(TABLES / "pub_tab06b_track2_live_openrouter.csv", index=False)
    print(f"\nDONE! Total live OpenRouter spend across {budget.calls} calls: ${budget.spent_usd:.4f} (limit ${MAX_BUDGET_USD:.2f})")
    print("Saved live Track 2 table to results/tables/pub_tab06b_track2_live_openrouter.csv")


if __name__ == "__main__":
    main()
