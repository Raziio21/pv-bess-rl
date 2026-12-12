"""Support design x meter matrix under perfect foresight: battery value for four premium designs (none, monthly
reference, hourly reference equal to the plant's own price, monthly reference suspended at negative prices) and
three meters (generation meter on PV at the inverter, export meter counting discharge, export meter excluding
discharge). Same main sample, plant B terms (strike 453 CNY/MWh, ratio 0.5), price-taker and battery as k_sweep.py.
The generation meter pays the premium on PV when generated, whether exported or stored, so a charged MWh forgoes
only the spot price. Usage: python design_matrix.py DATAROOT"""
import sys, pathlib
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import exp
from pvbess import EnvParams, BatteryParams
ROOT = next((a for a in sys.argv[1:] if not a.startswith("--")), ".")
WIN = ("2026-01-01", "2026-09-17"); STRIKE, RATIO = 453.0, 0.5
ANN = (1 - 1.06 ** -15) / 0.06; OM = 0.015
END_SOC = "--end-soc" in sys.argv


def solve(price, pv, v_pv, v_chg, v_dis, bp, ep):
    """max Σ v_pv·x + v_dis·d − v_chg·c − deg·(c+d), x = pv − u − c; returns value and schedule."""
    n = len(price); I = sparse.identity(n, format="csr"); Z = sparse.csr_matrix((n, n))
    shift = sparse.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    A_eq = sparse.hstack([-bp.eta_charge * I, I / bp.eta_discharge, Z, I - shift], format="csr")
    A_ub = sparse.vstack([sparse.hstack([-I, I, -I, Z]), sparse.hstack([I, Z, I, Z])], format="csr")
    b_eq = np.zeros(n); b_eq[0] = bp.soc_init * bp.energy_mwh
    if END_SOC and bp.power_mw > 0:
        # end the sample at the initial state of charge (check only)
        A_eq = sparse.vstack([A_eq, sparse.hstack([Z[:1], Z[:1], Z[:1], sparse.csr_matrix(([1.0], ([0], [n - 1])), shape=(1, n))])], format="csr")
        b_eq = np.append(b_eq, bp.soc_init * bp.energy_mwh)
    b_ub = np.concatenate([ep.grid_limit_mw - pv, pv])
    deg = bp.deg_cost_per_mwh
    # objective written as minimisation; the constant Σ v_pv·pv is added back below
    cost = np.concatenate([v_chg + deg, -v_dis + deg, v_pv, np.zeros(n)])
    bounds = [(0, bp.power_mw)] * (2 * n) + [(0, float(x)) for x in pv] + [(bp.soc_min * bp.energy_mwh, bp.soc_max * bp.energy_mwh)] * n
    r = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert r.success, r.message
    x = r.x; c, d, u = x[:n], x[n:2 * n], x[2 * n:3 * n]
    if bp.power_mw > 0 and np.minimum(c, d).sum() > 1e-6:
        # the LP charges and discharges in the same hour; add binary z_t (1 = may charge) to forbid it
        from scipy.optimize import milp, LinearConstraint, Bounds
        Pm = bp.power_mw
        A = sparse.vstack([sparse.hstack([A_eq, sparse.csr_matrix((A_eq.shape[0], n))]), sparse.hstack([A_ub, sparse.csr_matrix((2 * n, n))]),
                           sparse.hstack([I, Z, Z, Z, -Pm * I]), sparse.hstack([Z, I, Z, Z, Pm * I])], format="csr")
        lo = np.concatenate([b_eq, np.full(2 * n, -np.inf), np.full(n, -np.inf), np.full(n, -np.inf)])
        up = np.concatenate([b_eq, b_ub, np.zeros(n), np.full(n, Pm)])
        lb = np.array([b[0] for b in bounds] + [0] * n, float); ub = np.array([b[1] for b in bounds] + [1] * n, float)
        r = milp(np.concatenate([cost, np.zeros(n)]), constraints=LinearConstraint(A, lo, up), bounds=Bounds(lb, ub),
                 integrality=np.concatenate([np.zeros(4 * n), np.ones(n)]), options={"mip_rel_gap": 1e-6})
        assert r.success, r.message
        x = r.x; c, d, u = x[:n], x[n:2 * n], x[2 * n:3 * n]
    val = float(v_pv @ pv) - float(cost @ x[:4 * n])
    return val, c, d, u


def main():
    ep0 = EnvParams(bess_export_counts=1.0)
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=STRIKE, ratio=RATIO, ep=ep0)
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    p, pv, pm = (d[c].to_numpy(float) for c in ("price", "pv_mw", "premium"))
    prem = {"No support": np.zeros_like(p), "Monthly reference": pm, "Hourly reference": RATIO * (STRIKE - p),
            "Monthly, suspended at negative prices": np.where(p < 0, 0.0, pm)}
    bp0 = BatteryParams(power_mw=0.0, energy_mwh=bp.energy_mwh)
    rows = []
    for dn, q in prem.items():
        meters = {"Generation meter": (p + q, p, p), "Export meter, discharge counts": (p + q, p + q, p + q),
                  "Export meter, discharge excluded": (p + q, p + q, p)}
        for mn, (vpv, vch, vds) in meters.items():
            vb, c, dd, u = solve(p, pv, vpv, vch, vds, bp, ep)
            vn, *_ = solve(p, pv, vpv, vch, vds, bp0, ep)
            overlap = float(np.minimum(c, dd).sum())
            net = (vb - vn) / yrs; thr = float((c + dd).sum()) / yrs
            gross = net + thr * bp.deg_cost_per_mwh
            rows.append(dict(design=dn, meter=mn, value_mcny=net / 1e6, stored_mwh_yr=float(c.sum()) / yrs,
                             breakeven=gross * ANN / (1 + OM * ANN) / (bp.energy_mwh * 1000), overlap_mwh=overlap))
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows); T.to_csv(HERE.parents[1] / "results" / ("design_matrix_endsoc.csv" if END_SOC else "design_matrix.csv"), index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
