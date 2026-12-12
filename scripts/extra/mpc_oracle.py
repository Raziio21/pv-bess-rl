"""MPC with perfect knowledge of the next 24 hours of real-time prices (PV still forecast), comparison sample.
Shows how much of the gap to perfect foresight is price uncertainty. Usage: python mpc_oracle.py DATAROOT"""
import sys, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import exp
from pvbess import baselines
rows = []
for plant in "ABC":
    df, P, V, split, bp, ep = exp.prepare(sys.argv[1], plant=plant)
    lo, hi = df.index.searchsorted(pd.Timestamp("2025-11-01")), df.index.searchsorted(pd.Timestamp("2026-05-01"))
    d = df.iloc[lo:hi]
    p = df["price"].to_numpy(float); n = len(df)
    idx = np.minimum(np.arange(n)[:, None] + np.arange(1, P.shape[1] + 1)[None, :], n - 1)
    Po = p[idx]
    net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())
    nb = baselines.no_battery(d, bp, ep); pf = baselines.perfect_foresight(d, bp, ep)
    dd = d.copy(); dd["price_now"] = dd["price"]; dd["price_fcst"] = dd["price"]; dd["premium_fcst"] = dd["premium"]   # the oracle also times curtailment with the realised price
    nbp = baselines.no_battery_perfect(d, bp, ep)
    o = baselines.mpc(dd, bp, ep, Po[lo:hi], V[lo:hi], now_col="price_now")
    rows.append(dict(plant=plant, oracle_gain=net(o) - net(nbp), pf_gain=baselines.pf_gain(pf), share_pct=100 * (net(o) - net(nbp)) / baselines.pf_gain(pf)))
T = pd.DataFrame(rows); print(T.round(2).to_string(index=False))
T.to_csv(HERE.parents[1] / "results" / "mpc_oracle.csv", index=False)
