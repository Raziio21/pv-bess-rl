"""Interaction of the price environment with the CfD premium and the metering coefficient (added 2 Dec 2026).

Grid for plant A, price-taker settlement, MPC and perfect foresight: mechanism ratio 0.25 / 0.5 / 1.0 at a mechanism
price of 453 CNY/MWh, k = 0 / 0.5 / 1 / 1/η, plus no CfD, in three price periods with different midday dips:
  pre-reform  user-side price, 1 Jan – 31 Oct 2025
  comparison  user-side price, 1 Nov 2025 – 30 Apr 2026
  main        generator-side nodal reference price, 1 Jan – 16 Sep 2026
For each cell it reports the battery value, the loss against no CfD, and the wedge term w·C of Proposition 2 with
C the PV energy stored without a CfD. Writes results/interact.csv.
Usage: python interact.py ROOT [nproc]
"""
import sys, os, pathlib
from multiprocessing import Pool
import pandas as pd
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]
ROOT = sys.argv[1]; NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PERIODS = {"pre-reform": ("usp", "2025-01-01,2025-11-01"), "comparison": ("usp", "2025-11-01,2026-05-01"), "main": ("ext", "2026-01-01,2026-09-17")}
ETA = 0.95 * 0.95

def job(args):
    period, cfd, k, ratio = args
    sample, win = PERIODS[period]
    os.environ["PVBESS_WIN"] = win
    sys.argv = ["factorial.py", ROOT, sample, "1"]
    sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
    import importlib, factorial
    importlib.reload(factorial)
    out = factorial.run_cell((cfd, "PT", k, ratio))
    for o in out: o["period"] = period
    return out

if __name__ == "__main__":
    cells = [(p, "off", 1, 0.0) for p in PERIODS]
    cells += [(p, "on", k, r) for p in PERIODS for r in (0.25, 0.5, 1.0) for k in (0.0, 0.5, 1.0, round(1 / ETA, 4))]
    with Pool(NPROC) as pool:
        rows = [x for out in pool.imap(job, cells, chunksize=1) for x in out]
    t = pd.DataFrame(rows)
    t = t[t.strategy != "无储能"].copy()
    t["strategy"] = t.strategy.map({"MPC": "MPC", "完美预见": "PF"})
    base = t[t.cfd == "off"].set_index(["period", "strategy"])
    def add(r):
        b = base.loc[(r.period, r.strategy)]
        w = (1 - ETA * (r.k if r.cfd == "on" else 1)) * r.mean_premium if r.cfd == "on" else 0.0
        return pd.Series(dict(value_off=b.bess_value_wan / 100, loss=(b.bess_value_wan - r.bess_value_wan) / 100,
                              wedge=w, wedge_term=w * b.pv_charged_mwh_yr / 1e6,
                              spread_per_mwh=b.bess_value_wan * 1e4 / b.pv_charged_mwh_yr))
    t = pd.concat([t, t.apply(add, axis=1)], axis=1)
    t.to_csv(REPO / "results/interact.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["period", "strategy", "cfd", "k", "ratio", "mean_premium", "bess_value_wan", "value_off", "loss", "wedge", "wedge_term", "spread_per_mwh"]].round(3).to_string(index=False))
