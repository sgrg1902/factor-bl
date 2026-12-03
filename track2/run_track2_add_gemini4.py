"""Append live ``google/gemini-4-hydrogen`` Track 2 calibration + contamination-audit
results to ``results/tables/pub_tab06b_track2_live_openrouter.csv``.

Uses 15 stratified dates (one per calendar year 2010-2024) with
``reasoning={"effort": "none"}`` and a strict hard spend cap of ``$0.80`` so
cumulative OpenRouter spend across all three frontier models stays safely below
the user's ``$1.20`` ceiling.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from run_track2_live_openrouter import (BUCKET_SIGMAS, OPENROUTER_URL,
                                        BudgetTracker, build_compact_state,
                                        extract_json)
from src.backtest import build_bases, quarter_ends, rebalance_dates
from src.black_litterman import ewma_covariance, posterior
from src.data_loader import DataStore
from src.factors import drop_market_factor
from src.modern_forecasters import calibration_metrics

ROOT = Path(__file__).parent
ENV_PATH = ROOT.parent.parent / ".env"
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"

MODEL_ID = "google/gemini-4-hydrogen"
PROMPT_PRICE = 1.50e-6
COMP_PRICE = 7.50e-6
HARD_CAP_USD = 0.80  # Keeps cumulative total well below $1.20


def call_g4(api_key: str, system_msg: str, user_msg: str,
            temperature: float = 0.0, max_tokens: int = 550) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/group-17865/factor-bl",
        "X-Title": "Factor-BL Track2 Gemini-4-Hydrogen",
    }
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "reasoning": {"effort": "none"},
    }
    for attempt in range(6):
        t0 = time.perf_counter()
        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
        latency_ms = (time.perf_counter() - t0) * 1e3
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(20.0, (1.8 ** attempt) + 0.5))
            continue
        if resp.status_code == 400 and "reasoning" in payload:
            # Fallback if provider rejects reasoning param
            payload.pop("reasoning", None)
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()

    data = resp.json()
    content = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage", {})
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", 0))
    cost = usage.get("cost")
    if cost is None:
        cost = ptok * PROMPT_PRICE + ctok * COMP_PRICE
    return {
        "content": content,
        "latency_ms": latency_ms,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "cost_usd": float(cost),
    }


def main():
    load_dotenv(ENV_PATH)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(f"OPENROUTER_API_KEY missing in {ENV_PATH}")

    store = DataStore(RAW, "2000-01-03", "2024-12-31")
    panel = store.panel(30)
    cal = panel.excess.index
    retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp("2024-12-31"))
    bases = build_bases(panel, retrain, 3, 504)
    bases_dn = {d: drop_market_factor(b) for d, b in bases.items()}
    rebalances = rebalance_dates(cal, pd.Timestamp("2010-01-04"), pd.Timestamp("2024-12-15"), 5)

    # 15 stratified dates (1 per calendar year 2010..2024)
    chosen = []
    for yr in range(2010, 2025):
        yd = rebalances[rebalances.year == yr]
        chosen.append(yd[len(yd) // 2])
    chosen = pd.DatetimeIndex(chosen)
    print(f"Running {MODEL_ID} on {len(chosen)} stratified anonymised dates (hard cap ${HARD_CAP_USD:.2f}).",
          flush=True)

    snapshots = []
    for dt in chosen:
        win = panel.excess.loc[:dt].tail(60)
        basis = bases_dn[max(d for d in bases_dn if d <= dt)]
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

    budget = BudgetTracker(HARD_CAP_USD)
    new_rows = []
    mc_samples = 5

    for arm_name, n_views, prefix in (
        ("Factor views (K=2 drop-F1, Cell B)", 2, "F"),
        ("Asset views (N=30, Cell A)", 30, "A"),
    ):
        keys = [f"{prefix}{j+1}" for j in range(n_views)]

        # (1) Contamination audit
        audit_hits = 0
        sys_audit = 'You are a quantitative evaluator. Output JSON only: {"year": <int 2010..2024>}.'
        def _audit(s):
            txt = s["txt_f"] if n_views == 2 else s["txt_a"]
            usr = f"Anonymised weekly series statistics:\n{txt}\nGuess calendar year (2010-2024)."
            return s["year"], call_g4(api_key, sys_audit, usr, temperature=0.0, max_tokens=40)

        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_audit, s) for s in snapshots]):
                budget.check()
                ty, res = fut.result()
                budget.record(res["cost_usd"])
                if extract_json(res["content"]).get("year") == ty:
                    audit_hits += 1
        audit_acc = audit_hits / len(snapshots)
        chance_bound = (1.0 / 15.0) + 1.96 * np.sqrt((1.0 / 15.0) * (14.0 / 15.0) / len(snapshots))
        print(f"  [{arm_name}] Year audit: {audit_hits}/{len(snapshots)} ({audit_acc:.1%}, bound {chance_bound:.1%}) | spent=${budget.spent_usd:.4f}",
              flush=True)

        # (2) Single-Pass 7-Bucket (System-One style)
        sys_s1 = (
            "You are a calibrated probabilistic decision model. For each series key, output a "
            "7-element probability array summing to 1.0 over next-week excess return buckets "
            "[-2s, -1s, -0.5s, 0s, +0.5s, +1s, +2s]. Return ONLY compact JSON mapping each key to 7 floats."
        )
        def _s1(idx_s):
            idx, s = idx_s
            txt = s["txt_f"] if n_views == 2 else s["txt_a"]
            usr = f"Series:\n{txt}\nReturn JSON with all {n_views} keys ({keys[0]}..{keys[-1]}), each a 7-prob list."
            return idx, call_g4(api_key, sys_s1, usr, temperature=0.0,
                                max_tokens=160 if n_views == 2 else 1000)

        s1_probs = np.full((len(snapshots), n_views, 7), 1.0 / 7.0)
        s1_q = np.zeros((len(snapshots), n_views))
        s1_om = np.zeros((len(snapshots), n_views))
        s1_lat, s1_tok, s1_cost = [], [], 0.0

        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_s1, (i, s)) for i, s in enumerate(snapshots)]):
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
                        s1_probs[idx, j] = p / p.sum()
                    centers = vols[j] * BUCKET_SIGMAS
                    mu_j = float(np.sum(s1_probs[idx, j] * centers))
                    var_j = float(np.sum(s1_probs[idx, j] * (centers - mu_j) ** 2))
                    s1_q[idx, j] = mu_j
                    s1_om[idx, j] = max(var_j, 1e-10)

        # (3) Generative 5-Sample MC (Lee et al. style)
        sys_mc = (
            "You are a financial analyst. Briefly reason in one sentence, then predict next-week "
            "excess return in z-score units (float in [-2.5, +2.5]) for each key. "
            'Return JSON: {"reason": "...", "preds": {"key": float, ...}}.'
        )
        def _mc(task):
            idx, s_i, s = task
            txt = s["txt_f"] if n_views == 2 else s["txt_a"]
            usr = f"Snapshot (sample {s_i+1}):\n{txt}\nPredict next-week z-score for all {n_views} keys ({keys[0]}..{keys[-1]})."
            return idx, s_i, call_g4(api_key, sys_mc, usr, temperature=0.8,
                                     max_tokens=160 if n_views == 2 else 600)

        mc_draws = np.zeros((len(snapshots), mc_samples, n_views))
        mc_lat = np.zeros(len(snapshots))
        mc_tok = np.zeros(len(snapshots))
        mc_cost = 0.0
        tasks = [(i, si, s) for i, s in enumerate(snapshots) for si in range(mc_samples)]
        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_mc, t) for t in tasks]):
                budget.check()
                idx, si, res = fut.result()
                budget.record(res["cost_usd"])
                mc_lat[idx] += res["latency_ms"]
                mc_tok[idx] += res["completion_tokens"]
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
                    mc_draws[idx, si, j] = z * vols[j]

        mc_q = mc_draws.mean(axis=1)
        mc_om = np.maximum(mc_draws.var(axis=1, ddof=1), 1e-10)

        rl_mat = np.vstack([s["rl_f"] if n_views == 2 else s["rl_a"] for s in snapshots])
        edges = np.quantile(rl_mat, np.linspace(0, 1, 8), axis=0)
        centers_mat = 0.5 * (edges[:-1] + edges[1:])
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

        def _ic_sl(fm, ym):
            ff, yy = fm.ravel(), ym.ravel()
            if np.std(ff) < 1e-12:
                return 0.0, 0.0
            return float(np.corrcoef(ff, yy)[0, 1]), float(np.polyfit(ff, yy, 1)[0])

        ic_s1, sl_s1 = _ic_sl(s1_q, rl_mat)
        ic_mc, sl_mc = _ic_sl(mc_q, rl_mat)

        for paradigm, cal, ic_v, sl_v, dof_v, lat_v, tok_v, cst_v in (
            ("Single-Pass 7-Bucket (System-One style)", cal_s1, ic_s1, sl_s1,
             float(np.mean(dof_s1)), float(np.mean(s1_lat)), float(np.mean(s1_tok)), s1_cost),
            (f"Generative {mc_samples}-Sample MC (Lee et al. style)", cal_mc, ic_mc, sl_mc,
             float(np.mean(dof_mc)), float(np.mean(mc_lat)), float(np.mean(mc_tok)), mc_cost),
        ):
            row = {
                "model": MODEL_ID,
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
            new_rows.append(row)
            print(f"  {paradigm:42s} | ECE={cal['ece']:.3f} Brier={cal['brier']:.3f} "
                  f"DoF={dof_v:.2f} IC={ic_v:+.3f} lat={lat_v:.0f}ms tok={tok_v:.0f} cost=${cst_v:.4f}",
                  flush=True)

    out_path = TABLES / "pub_tab06c_gemini4_hydrogen.csv"
    pd.DataFrame(new_rows).to_csv(out_path, index=False)
    print(f"\nDONE {MODEL_ID}! Spend across {budget.calls} calls: ${budget.spent_usd:.4f} (cap ${HARD_CAP_USD:.2f})")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
