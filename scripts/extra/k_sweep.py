"""Battery value against the share k of discharge counted as mechanism volume (price-taker, plant B CfD terms),
and the investment decision when k is unknown. k = 1/eta corresponds to metering PV at the inverter (stored PV
earns the premium when it is generated). Usage: python k_sweep.py DATAROOT"""
import sys, pathlib
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
ROOT = sys.argv[1]; WIN = ("2026-01-01", "2026-09-17")
ETA = 0.95 * 0.95
KS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1 / ETA]
ANN = (1 - 1.06 ** -15) / 0.06; OM = 0.015; E_KWH = 40000

def run(k):
    import exp
    from pvbess import EnvParams, baselines
    ep = EnvParams(bess_export_counts=float(k))
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.5, ep=ep)
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())
    nb = baselines.no_battery(d, bp, ep); m = baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi]); pf = baselines.perfect_foresight(d, bp, ep)
    out = {}
    for s, r in (("MPC", m), ("PF", pf)):
        deg = float(r["deg_cost"].sum())
        g = baselines.pf_gain(r) if s == "PF" else net(r) - net(nb)
        out[s] = dict(value=g / yrs / 1e6, gross=(g + deg) / yrs / 1e6,
                      cycles=float(r["p_bat_mw"].abs().sum()) / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs)
    return dict(k=k, premium=float(d["premium"].mean()), **{f"{s}_{q}": v for s, o in out.items() for q, v in o.items()})

if __name__ == "__main__":
    with Pool(2) as p:
        T = pd.DataFrame(p.map(run, KS))
    T["breakeven_MPC"] = T.MPC_gross * 1e6 * ANN / (1 + OM * ANN) / E_KWH
    print(T.round(3).to_string(index=False))
    T.to_csv(HERE.parents[1] / "results" / "k_sweep.csv", index=False)
    # decision analysis between k=1 and k=0 with prior p = P(k=1)
    be1, be0 = float(T.loc[T.k == 1.0, "breakeven_MPC"].iloc[0]), float(T.loc[T.k == 0.0, "breakeven_MPC"].iloc[0])
    scale = (1 + OM * ANN) * E_KWH / 1e6          # million CNY of NPV per CNY/kWh of headroom
    rows = []
    for p in (0.25, 0.5, 0.75):
        be_exp = p * be1 + (1 - p) * be0
        for X in (300, 400, 600, 800):
            npv1, npv0 = scale * (be1 - X), scale * (be0 - X)
            evpi = p * max(npv1, 0) + (1 - p) * max(npv0, 0) - max(p * npv1 + (1 - p) * npv0, 0)
            rows.append(dict(p_k1=p, breakeven_expected=be_exp, capex=X, npv_k1=npv1, npv_k0=npv0, evpi_musd=evpi))
        rows.append(dict(p_k1=p, breakeven_expected=be_exp, capex="max", evpi_musd=p * (1 - p) * (be1 - be0) * scale))
    DA = pd.DataFrame(rows); print(DA.round(2).to_string(index=False))
    DA.to_csv(HERE.parents[1] / "results" / "k_decision.csv", index=False)
