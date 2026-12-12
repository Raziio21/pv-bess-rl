"""Numerical checks of the equivalence and envelope results (added 2026-12-01).

(1) Equal-wedge test. Settings (ratio, k) with the same wedge (1 - eta*k) * premium and premiums above the
    price floor should give the same battery schedule and the same battery value.
(2) Envelope test. Under perfect foresight, dV/d(ratio) = -(1 - eta*k) * sum_t (strike - R_m) * c_t,
    so V(ratio_j) - V(ratio_i) equals minus the integral of the wedge-weighted stored energy.
Usage: python theory_equiv.py DATAROOT
"""
import sys, pathlib
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
ROOT = sys.argv[1]; WIN = ("2026-01-01", "2026-09-17")
ETA = 0.95 * 0.95; STRIKE = 453.0


def run(cell):
    ratio, k, do_mpc = cell
    import exp
    from pvbess import EnvParams, baselines
    ep = EnvParams(bess_export_counts=float(k))
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=STRIKE, ratio=ratio, ep=ep)
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())
    nb = baselines.no_battery(d, bp, ep)
    out = dict(ratio=ratio, k=k, premium=float(d["premium"].mean()), premium_min=float(d["premium"].min()),
               wedge=(1 - ETA * k) * float(d["premium"].mean()))
    res = {"PF": baselines.perfect_foresight(d, bp, ep)}
    if do_mpc:
        res["MPC"] = baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi])
    gap = (STRIKE - (STRIKE - d["premium"] / ratio)).to_numpy() if ratio > 0 else np.zeros(len(d))   # strike - R_m
    sched = {}
    for s, r in res.items():
        c = (-r["p_bat_mw"].clip(upper=0)).to_numpy()
        out[f"{s}_value"] = (baselines.pf_gain(r) if s == "PF" else net(r) - net(nb)) / yrs / 1e6
        out[f"{s}_charged"] = c.sum() / yrs
        out[f"{s}_curtail"] = float(r["curtail_mw"].sum()) / yrs
        out[f"{s}_gapC"] = float((gap * c).sum()) / yrs / 1e6      # sum (strike - R_m) c_t, million CNY/yr per unit ratio
        sched[s] = r["p_bat_mw"].to_numpy()
    out["nb_curtail"] = float(nb["curtail_mw"].sum()) / yrs
    return out, sched


if __name__ == "__main__":
    base = 0.5
    eq = [(base, 0.0, True), (base / (1 - ETA * 0.25), 0.25, True), (base / (1 - ETA * 0.5), 0.5, True)]
    env = [(a, 0.0, False) for a in (0.4, 0.6, 0.7, 0.8, 0.9, 1.0)] + [(a, 1.0, False) for a in (0.5, 0.75, 1.0)]
    with Pool(2) as p:
        R = p.map(run, eq + env, chunksize=1)
    T = pd.DataFrame([r[0] for r in R])
    pd.set_option("display.width", 250)
    print(T.round(4).to_string(index=False))
    T.to_csv(HERE.parents[1] / "results" / "theory_equiv.csv", index=False)
    # (1) equal-wedge schedules
    rows = []
    for s in ("PF", "MPC"):
        ref = R[0][1][s]
        for j in (1, 2):
            diff = np.abs(R[j][1][s] - ref)
            rows.append(dict(strategy=s, k=eq[j][1], ratio=eq[j][0], max_abs_mw=diff.max(), hours_diff=int((diff > 1e-3).sum()),
                             value_diff_million=T.loc[j, f"{s}_value"] - T.loc[0, f"{s}_value"]))
    E = pd.DataFrame(rows); print(E.round(5).to_string(index=False))
    E.to_csv(HERE.parents[1] / "results" / "theory_equal_wedge.csv", index=False)
    # (2) envelope: k = 0 grid (0.4, 0.5, ..., 1.0)
    g = T[(T.k == 0.0)].sort_values("ratio").reset_index(drop=True)
    integ = -np.trapezoid(g.PF_gapC, g.ratio)
    print("k=0 envelope: V(1.0)-V(0.4) simulated %.4f, integral %.4f" % (g.PF_value.iloc[-1] - g.PF_value.iloc[0], integ))
    steps = pd.DataFrame({"ratio_from": g.ratio[:-1].values, "ratio_to": g.ratio[1:].values,
                          "dV_sim": np.diff(g.PF_value), "dV_env": -0.5 * (g.PF_gapC[:-1].values + g.PF_gapC[1:].values) * np.diff(g.ratio)})
    print(steps.round(4).to_string(index=False))
    steps.to_csv(HERE.parents[1] / "results" / "theory_envelope.csv", index=False)
