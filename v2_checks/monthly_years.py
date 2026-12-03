import sys; sys.path.insert(0, "/home/seqaeon/Downloads/Finance/Capstone Project/final/factor-bl")
import numpy as np, pandas as pd
from run_publication_v2 import CACHE, EVAL_START, RAW, SAMPLE_END, SAMPLE_START
from src.backtest import BacktestParams, build_bases, quarter_ends, run_cell
from src.data_loader import DataStore
from src.evaluation import value_added, information_ratio
store = DataStore(RAW, SAMPLE_START, SAMPLE_END); panel = store.panel(30)
cal = panel.excess.index
bases = build_bases(panel, quarter_ends(cal, pd.Timestamp("2008-12-01"), pd.Timestamp(SAMPLE_END)), 3, 504)
a = pd.read_pickle(CACHE / "pub_ridge_asset_u30_k3_h21.pkl")["forecast"]
f = pd.read_pickle(CACHE / "pub_ridge_factor_u30_k3_h21.pkl")["forecast"]
p = BacktestParams(horizon=21, omega_window=12, omega_minimum=6, scale_omega_by_tau=False,
                   center_on_pi=True, drop_f1=True, tc_hurdle_mult=0.0)
t0, t1 = pd.Timestamp(EVAL_START), pd.Timestamp(SAMPLE_END)
for cell, aa, ff in (("A", a, None), ("B", None, f)):
    live = run_cell(cell, panel, bases, aa, ff, p, t0, t1)
    ctrl = run_cell(cell, panel, bases, aa, ff, p, t0, t1, neutral=True, omega_override=live.omega_path)
    va = value_added(live.returns_net, ctrl.returns_net)
    yr = va.groupby(va.index.year).sum() * 1e4
    print(cell, "IR(VA)", round(information_ratio(va, periods=12), 3), "total bps", round(yr.sum(), 1),
          "| 2020:", round(yr.get(2020, 0), 1), "| ex-2020 per yr:", round((yr.sum() - yr.get(2020, 0)) / 14, 1),
          "| ctrl turnover", round(ctrl.turnover.mean(), 4), "live", round(live.turnover.mean(), 4))
    print("   ", " ".join(f"{y}:{v:+.0f}" for y, v in yr.items()))
    va_ex = va[va.index.year != 2020]
    print("    IR(VA) excluding 2020:", round(information_ratio(va_ex, periods=12), 3))
