"""Exact fixed-schedule identity for the CfD loss (theory section, Proposition 3).

For a schedule (c, d) and the hours U in which the plant would curtail without a CfD,
    V0(s) - Vpi(s) = sum_t pi_t (c_t - k d_t)  +  sum_{t in U} p_t c_t ,
the wedge term plus the realised price of the PV stored in hours the plant would otherwise curtail.
The script evaluates both terms on the no-CfD schedules of MPC and perfect foresight and compares them with the
simulated loss, and splits the perfect-foresight gain into storage and perfectly timed curtailment.
Writes results/curtail_term.csv. Usage: python scripts/extra/curtail_term.py ROOT [ext|usp]
"""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
ROOT = sys.argv[1]; SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "ext"
WIN = {"ext": ("2026-01-01", "2026-09-17"), "usp": ("2025-11-01", "2026-05-01")}[SAMPLE]
import exp
from pvbess import EnvParams, baselines

def setup(ratio, k):
    ep = EnvParams(bess_export_counts=float(k))
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source=SAMPLE, strike=453.0, ratio=ratio, ep=ep)
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    return df.iloc[lo:hi], P[lo:hi], V[lo:hi], bp, ep
net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())
d0, P0, V0, bp, ep0 = setup(0.0, 1)
yrs = len(d0) / 8760; M = 1e6 * yrs
nb0 = baselines.no_battery(d0, bp, ep0)
nbp = baselines.no_battery(d0.assign(price_fcst=d0["price"]), bp, ep0)       # no battery, perfectly timed curtailment
res0 = {"MPC": baselines.mpc(d0, bp, ep0, P0, V0), "PF": baselines.perfect_foresight(d0, bp, ep0)}
info = (net(nbp) - net(nb0)) / M
rows = []
for k in (1, 0):
    d1, P1, V1, _, ep1 = setup(0.5, k)
    nb1 = baselines.no_battery(d1, bp, ep1)
    res1 = {"MPC": baselines.mpc(d1, bp, ep1, P1, V1), "PF": baselines.perfect_foresight(d1, bp, ep1)}
    p, pi = d0["price"].to_numpy(float), d1["premium"].to_numpy(float)
    for s in ("MPC", "PF"):
        r0, r1 = res0[s], res1[s]
        c, dis = (-r0["p_bat_mw"].clip(upper=0)).to_numpy(), r0["p_bat_mw"].clip(lower=0).to_numpy()
        base = nb0 if s == "MPC" else nbp                       # like-for-like baseline: same curtailment information
        U = (base["export_mw"].to_numpy() <= 1e-9) & (d0["pv_mw"].to_numpy() > 0)      # hours in which the no-battery plant curtails
        v0, v1 = (net(r0) - net(base)) / M, (net(r1) - net(nb1)) / M
        wedge = float((pi * (c - k * dis)).sum()) / M
        c1, dis1 = (-r1["p_bat_mw"].clip(upper=0)).to_numpy(), r1["p_bat_mw"].clip(lower=0).to_numpy()
        wedge1 = float((pi * (c1 - k * dis1)).sum()) / M          # the wedge on the schedule chosen under the CfD (lower bound of Proposition 2)
        curt = float((p * c)[U].sum()) / M
        rows.append(dict(sample=SAMPLE, k=k, strategy=s, value_no_cfd=v0, value_cfd=v1, loss_sim=v0 - v1, wedge_term=wedge, wedge_term_cfd_schedule=wedge1, stored_cfd_mwh_yr=c1.sum() / yrs, curtail_term=curt,
                         loss_fixed_schedule=wedge + curt, reoptimisation=v0 - v1 - wedge - curt,
                         stored_mwh_yr=c.sum() / yrs, stored_in_curtail_hours_mwh_yr=c[U].sum() / yrs, mean_price_in_those_hours=float((p * c)[U].sum() / max(c[U].sum(), 1e-9)),
                         curtail_hours=int(U.sum()), neg_price_hours=int((p < 0).sum()),
                         pf_gain_vs_rule_baseline=(net(res0["PF"]) - net(nb0)) / M, curtail_timing_value=info))
T = pd.DataFrame(rows); T.to_csv(REPO / f"results/curtail_term{'' if SAMPLE == 'ext' else '_' + SAMPLE}.csv", index=False)
print(T.round(3).T.to_string())
