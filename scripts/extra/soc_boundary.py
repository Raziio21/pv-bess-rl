"""Size of the month-boundary term in Proposition 1 (added 2 Dec 2026).
With stored energy carried across a month end, the CfD term on the battery is −w·C − k·π·η_d·ΔSOC_month (energy, MWh).
Evaluated on the MPC and perfect-foresight schedules of plant A at half the mechanism ratio, k = 1 and k = 0.
Writes results/soc_boundary.csv. Usage: python soc_boundary.py ROOT"""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
import exp
from pvbess import EnvParams, baselines
rows = []
for k in (1.0, 0.0):
    ep = EnvParams(bess_export_counts=k)
    df, P, V, split, bp, ep = exp.prepare(sys.argv[1], plant="A", price_source="ext", strike=453.0, ratio=0.5, ep=ep)
    lo, hi = df.index.searchsorted(pd.Timestamp("2026-01-01")), df.index.searchsorted(pd.Timestamp("2026-09-17"))
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    for s, r in (("MPC", baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi])), ("PF", baselines.perfect_foresight(d, bp, ep))):
        soc = r["soc"].to_numpy() * bp.energy_mwh
        m = d.index.to_period("M"); prem = d["premium"].groupby(m).mean()
        first = np.r_[True, m[1:] != m[:-1]]; idx = np.flatnonzero(first)
        e_start = np.r_[bp.soc_init * bp.energy_mwh, soc[idx[1:] - 1]]; e_end = soc[np.r_[idx[1:] - 1, len(soc) - 1]]
        dE = e_end - e_start
        term = (k * prem.to_numpy() * bp.eta_discharge * dE)
        c = (-r["p_bat_mw"].clip(upper=0)).sum()
        w = ((1 - bp.eta_charge * bp.eta_discharge * k) * d["premium"] * (-r["p_bat_mw"].clip(upper=0))).sum()
        rows.append(dict(k=k, strategy=s, boundary_term_sum_million_yr=float(term.sum()) / yrs / 1e6,
                         boundary_term_abs_max_month_cny=float(np.abs(term).max()), max_abs_dE_mwh=float(np.abs(dE).max()),
                         wedge_term_million_yr=float(w) / yrs / 1e6))
T = pd.DataFrame(rows); T.to_csv(REPO / "results/soc_boundary.csv", index=False); print(T.round(4).to_string(index=False))
