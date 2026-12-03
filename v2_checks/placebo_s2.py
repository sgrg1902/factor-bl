"""Zero-skill time-shift placebo for the V2 weekly headline (Ridge, Stage II, kappa = 0.25c).

Rolls the cached asset and factor forecasts by the same random number of weeks,
so the forecasts keep their dispersion and cross-sectional shape but lose their
timing, then reruns the unchanged Stage II pipeline (Omega recomputed, own
neutral controls).  Also reports live versus control turnover and cost drag for
the observed run.
"""
import sys
import time

import numpy as np
import pandas as pd

REPO = "/home/seqaeon/Downloads/Finance/Capstone Project/final/factor-bl"
sys.path.insert(0, REPO)

from run_publication_v2 import (CACHE, EVAL_START, RAW, SAMPLE_END,  # noqa: E402
                                SAMPLE_START)
from src.backtest import (BacktestParams, build_bases, quarter_ends,  # noqa: E402
                          run_cell)
from src.data_loader import DataStore  # noqa: E402
from src.evaluation import information_ratio, value_added  # noqa: E402

N_DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else "placebo_draws.csv"

store = DataStore(RAW, SAMPLE_START, SAMPLE_END)
panel = store.panel(30)
cal = panel.excess.index
retrain = quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END))
bases = build_bases(panel, retrain, 3, 504)

a_out = pd.read_pickle(CACHE / "fc_ridge_asset_u30_k3.pkl")
f_out = pd.read_pickle(CACHE / "fc_ridge_factor_u30_k3.pkl")
params = BacktestParams(scale_omega_by_tau=False, center_on_pi=True,
                        drop_f1=True, tc_hurdle_mult=0.25)
t0, t1 = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)


def run_pair(afc, ffc):
    out = {}
    for cell in ("A", "B"):
        a = afc if cell == "A" else None
        f = ffc if cell == "B" else None
        live = run_cell(cell, panel, bases, a, f, params, t0, t1, neutral=False)
        ctrl = run_cell(cell, panel, bases, a, f, params, t0, t1, neutral=True,
                        omega_override=live.omega_path)
        out[cell] = (live, ctrl)
    return out


start = time.time()
obs = run_pair(a_out["forecast"], f_out["forecast"])
per = 252 / 5
for cell, (live, ctrl) in obs.items():
    va = value_added(live.returns_net, ctrl.returns_net)
    gva = value_added(live.returns_gross, ctrl.returns_gross)
    print(f"cell {cell}: IR(VA) net {information_ratio(va):+.3f} | VA net {va.mean()*per*1e4:+.1f} bps/yr"
          f" | VA gross {gva.mean()*per*1e4:+.1f} bps/yr | turnover live {live.turnover.mean():.4f}"
          f" ctrl {ctrl.turnover.mean():.4f} | cost live {live.costs.mean()*per*1e4:.1f}"
          f" ctrl {ctrl.costs.mean()*per*1e4:.1f} bps/yr", flush=True)
d_obs = (information_ratio(value_added(obs['B'][0].returns_net, obs['B'][1].returns_net))
         - information_ratio(value_added(obs['A'][0].returns_net, obs['A'][1].returns_net)))
print(f"observed dIR(B-A) = {d_obs:+.3f}   ({time.time()-start:.0f} s for one 2x2 pair)", flush=True)

rng = np.random.default_rng(7)
rows = []
afc, ffc = a_out["forecast"], f_out["forecast"]
n = len(afc)
for k in range(N_DRAWS):
    s = int(rng.integers(26, n - 26))
    a_s = pd.DataFrame(np.roll(afc.to_numpy(), s, axis=0), index=afc.index, columns=afc.columns)
    f_s = pd.DataFrame(np.roll(ffc.to_numpy(), s, axis=0), index=ffc.index, columns=ffc.columns)
    r = run_pair(a_s, f_s)
    ir = {c: information_ratio(value_added(r[c][0].returns_net, r[c][1].returns_net)) for c in r}
    rows.append({"draw": k, "shift_weeks": s, "ir_va_A": ir["A"], "ir_va_B": ir["B"],
                 "delta_ir": ir["B"] - ir["A"]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"draw {k+1}/{N_DRAWS} shift {s:4d}: dIR {ir['B']-ir['A']:+.3f} (B {ir['B']:+.3f}, A {ir['A']:+.3f})",
          flush=True)

if rows:
    d = pd.DataFrame(rows)["delta_ir"]
    print(f"placebo mean {d.mean():+.3f}, sd {d.std():.3f}, 95th pct {d.quantile(0.95):+.3f};"
          f" observed {d_obs:+.3f} sits at percentile {100*(d < d_obs).mean():.0f}")
