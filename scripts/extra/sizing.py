"""Battery sizing under different metering rules: annual value and break-even capital cost for a grid of
power ratings and durations, for k = 1/eta (PV metered at the inverter), 1 (discharge counts) and 0 (discharge
excluded), with the implementable MPC and with perfect foresight. Same sample, plant and CfD terms as k_sweep.py.
Usage: python sizing.py DATAROOT [n_workers]"""
import sys, pathlib, time
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
ROOT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 2
WIN = ("2026-01-01", "2026-09-17")
ETA = 0.95 * 0.95
KS = [1 / ETA, 1.0, 0.0]
POWERS = [5.0, 10.0, 20.0, 30.0, 40.0, 50.0]
HOURS = [0.5, 1.0, 2.0, 4.0, 6.0]
ANN = (1 - 1.06 ** -15) / 0.06; OM = 0.015
OUT = HERE.parents[1] / "results" / "sizing.csv"

def run(cfg):
    k, pmw, hrs = cfg
    import exp
    from pvbess import EnvParams, BatteryParams, baselines
    t0 = time.time()
    ep = EnvParams(bess_export_counts=float(k))
    bp = BatteryParams(power_mw=pmw, energy_mwh=pmw * hrs)
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.5, ep=ep, bp=bp)
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())
    nb = baselines.no_battery(d, bp, ep); m = baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi]); pf = baselines.perfect_foresight(d, bp, ep)
    row = dict(k=k, power_mw=pmw, hours=hrs, energy_mwh=pmw * hrs)
    for s, r in (("MPC", m), ("PF", pf)):
        deg = float(r["deg_cost"].sum())
        g = baselines.pf_gain(r) if s == "PF" else net(r) - net(nb)
        gross = (g + deg) / yrs                          # CNY/yr before degradation, as in k_sweep
        row[f"{s}_value"] = g / yrs / 1e6
        row[f"{s}_gross"] = gross / 1e6
        row[f"{s}_breakeven"] = gross * ANN / (1 + OM * ANN) / (pmw * hrs * 1000)   # CNY/kWh
        row[f"{s}_cycles"] = float(r["p_bat_mw"].abs().sum()) / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs
    row["seconds"] = time.time() - t0
    print(row, flush=True)
    return row

if __name__ == "__main__":
    cfgs = [(k, p, h) for k in KS for p in POWERS for h in HOURS]
    if len(sys.argv) > 3 and sys.argv[3] == "test":
        cfgs = [(1.0, 20.0, 2.0)]
    with Pool(NW) as pool:
        T = pd.DataFrame(pool.map(run, cfgs, chunksize=1))
    T.to_csv(OUT if len(cfgs) > 1 else OUT.with_name("sizing_test.csv"), index=False)
    print(T.round(3).to_string(index=False))
