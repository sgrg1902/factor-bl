import sys; sys.path.insert(0, "/home/seqaeon/Downloads/Finance/Capstone Project/final/factor-bl")
import numpy as np, pandas as pd
from run_publication_v2 import CACHE, EVAL_START, RAW, SAMPLE_END, SAMPLE_START
from src.backtest import BacktestParams, build_bases, quarter_ends, run_cell
from src.data_loader import DataStore
from src.evaluation import value_added
store = DataStore(RAW, SAMPLE_START, SAMPLE_END); panel = store.panel(30)
cal = panel.excess.index
bases = build_bases(panel, quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END)), 3, 504)
f_out = pd.read_pickle(CACHE / "fc_ridge_factor_u30_k3.pkl")
p = BacktestParams(scale_omega_by_tau=False, center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.25)
t0, t1 = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)
live = run_cell("B", panel, bases, None, f_out["forecast"], p, t0, t1)
ctrl = run_cell("B", panel, bases, None, f_out["forecast"], p, t0, t1, neutral=True, omega_override=live.omega_path)
tv = live.turnover
ev = tv[tv > 1e-4]
print("weeks with any trade:", len(ev), "of", len(tv), "| total turnover", round(tv.sum(), 3))
print("largest 8 trades:"); print(ev.sort_values(ascending=False).head(8).round(4).to_string())
va = value_added(live.returns_net, ctrl.returns_net)
cum = va.cumsum()
for y in range(2010, 2025):
    s = va[va.index.year == y]
    print(y, f"VA {s.sum()*1e4:+7.1f} bps", end=" | ")
print()
act = (live.weights - ctrl.weights).abs().sum(axis=1) / 2
print("active share (half L1 vs control): mean", round(act.mean(), 4), "max", round(act.max(), 4))
