"""Decomposition of the two-settlement loss and a penalty-aware real-time re-dispatch (added 2 Dec 2026).

Experiments on plant A, no CfD, D−1 DA price forecast, main sample (1 Jan – 16 Sep 2026):
  E1  fixed DA plan executed, all energy settled at the RT price            (commitment without the DA settlement)
  E2  rolling MPC, RT settlement                                             (price-taker benchmark)
  E3  fixed DA plan, two-settlement                                          (base implementable case)
  E4  DA plan + RT MPC re-dispatch, two-settlement, deviation charges ignored in dispatch
  E6  DA plan + penalty-aware RT re-dispatch: the RT MPC prices deviation from the cleared DA quantity beyond the
      tolerance band at beta1·|p_DA| per MWh (linear approximation of the charge)
Every two-settlement run is then charged the exact hourly deviation charge (twosettle.deviation_costs) at the same
beta1 and the clawback. Writes results/penalty_aware.csv.
Usage: python penalty_aware.py ROOT [DELTA]
"""
import sys, pathlib, numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
ROOT = sys.argv[1]; DELTA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
import exp
from pvbess import EnvParams, BatteryParams, baselines, twosettle
from pvbess.baselines import _prep, _rollout
from pvbess.env import default_sell_rule
from pvbess.data import build_lookahead

ep = EnvParams(); bp = BatteryParams()
df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.0, ep=ep)
lo, hi = df.index.searchsorted(pd.Timestamp("2026-01-01")), df.index.searchsorted(pd.Timestamp("2026-09-17"))
d = df.iloc[lo:hi]; P, V = P[lo:hi], V[lo:hi]
yrs = len(d) / 8760; dt = ep.dt_hours; PCAP = ep.grid_limit_mw
net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())

nb_ts = twosettle.run(d, bp, ep, "naive", with_battery=False)
plan = twosettle.run(d, bp, ep, "naive")                     # E3
q_da = plan["q_da"].to_numpy(float) / dt                     # cleared DA quantity, MW
nb_pt = baselines.no_battery(d, bp, ep)
mpc = baselines.mpc(d, bp, ep, P, V)                          # E2
p_rt, p_da = d["price"].to_numpy(float), d["price_da"].to_numpy(float)

# E1: same physical plan, all energy at RT price; baseline = no-battery plant at RT price
def rt_value(r):
    return float((r["export_mw"] * dt * p_rt).sum() + r["cfd_accrual"].sum() - r["deg_cost"].sum())
E1 = (rt_value(plan) - rt_value(nb_ts)) / yrs
E2 = (net(mpc) - net(nb_pt)) / yrs

class PenLP:
    """Horizon LP with deviation slack. Variables per step: c, d, u, e, sp, sn."""
    def __init__(self, n):
        I = sparse.identity(n, format="csr"); Z = sparse.csr_matrix((n, n))
        shift = sparse.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
        self.n = n
        self.A_eq = sparse.hstack([-bp.eta_charge * dt * I, dt / bp.eta_discharge * I, Z, I - shift, Z, Z], format="csr")
        # export x = pv − u − c + d
        self.A_ub = sparse.vstack([
            sparse.hstack([-I, I, -I, Z, Z, Z]),          #  x ≤ limit
            sparse.hstack([I, Z, I, Z, Z, Z]),            #  c + u ≤ pv  (no grid charging)
            sparse.hstack([-I, I, -I, Z, -I, Z]),         #  x − q − band ≤ sp
            sparse.hstack([I, -I, I, Z, Z, -I]),          #  q − band − x ≤ sn
        ], format="csr")
        self.eb = [(bp.soc_min * bp.energy_mwh, bp.soc_max * bp.energy_mwh)] * n
    def solve(self, v, pv, q, band, pen, soc0):
        n = self.n
        cost = np.concatenate([(v + bp.deg_cost_per_mwh) * dt, (-v + bp.deg_cost_per_mwh) * dt, v * dt, np.zeros(n), pen * dt, pen * dt])
        b_eq = np.zeros(n); b_eq[0] = soc0 * bp.energy_mwh
        b_ub = np.concatenate([ep.grid_limit_mw - pv, pv, q + band - pv, band - q + pv])
        bounds = [(0, bp.power_mw)] * (2 * n) + [(0, float(x)) for x in pv] + self.eb + [(0, None)] * (2 * n)
        r = linprog(cost, A_ub=self.A_ub, b_ub=b_ub, A_eq=self.A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not r.success: raise RuntimeError(r.message)
        x = r.x; return x[:n], x[n:2 * n]

def penalty_aware(beta):
    dd = _prep(d); H = P.shape[1] + 1; lp = PenLP(H)
    f = dd["price_fcst"].to_numpy(float); pv = dd["pv_mw"].to_numpy(float); pf = dd["premium_fcst"].to_numpy(float)
    n = len(dd)
    def ahead(a, t):
        idx = np.minimum(np.arange(t, t + H), n - 1); return a[idx]
    band_all = DELTA * np.maximum(q_da, 0.2 * PCAP)
    def policy(t, bat):
        pr = np.concatenate([[f[t]], P[t]]); pvh = np.concatenate([[pv[t]], V[t]])
        q = ahead(q_da, t); band = ahead(band_all, t); pen = beta * np.abs(ahead(p_da, t))
        c, dch = lp.solve(pr + pf[t], pvh, q, band, pen, bat.soc)
        return float(dch[0] - c[0]), default_sell_rule(f[t], pf[t])
    return _rollout(dd, bp, ep, policy)["p_bat_mw"].to_numpy()

def charged(r, beta):
    c = twosettle.deviation_costs(r, d, PCAP, DELTA)
    return (net(r) - net(nb_ts) - beta * c["penalty_per_beta"] - c["clawback"]) / yrs, c

cb = twosettle.deviation_costs(nb_ts, d, PCAP, DELTA)       # the no-battery plant pays its own charges too
rd = twosettle.run(d, bp, ep, "naive", rt_actions=mpc["p_bat_mw"].to_numpy())
rows = []
for beta in (0.0, 0.1, 0.2, 0.5, 1.0):
    base_charge = beta * cb["penalty_per_beta"] + cb["clawback"]
    v3, c3 = charged(plan, beta); v4, c4 = charged(rd, beta)
    pa = twosettle.run(d, bp, ep, "naive", rt_actions=penalty_aware(beta)) if beta > 0 else rd
    v6, c6 = charged(pa, beta)
    add = base_charge / yrs                                   # battery value is net of the no-battery plant's own charges
    rows.append(dict(delta=DELTA, beta1=beta, E1_plan_rt_settled=E1 / 1e6, E2_mpc_price_taker=E2 / 1e6,
                     E3_plan_two_settlement=(v3 + add) / 1e6, E4_redispatch_ignoring_charges=(v4 + add) / 1e6,
                     E6_penalty_aware_redispatch=(v6 + add) / 1e6,
                     F_plan=c3["penalty_per_beta"] / yrs / 1e6, F_redispatch=c4["penalty_per_beta"] / yrs / 1e6, F_penalty_aware=c6["penalty_per_beta"] / yrs / 1e6,
                     clawback_plan=c3["clawback"] / yrs / 1e6, clawback_redispatch=c4["clawback"] / yrs / 1e6, clawback_penalty_aware=c6["clawback"] / yrs / 1e6))
    print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
T = pd.DataFrame(rows); T.to_csv(REPO / f"results/penalty_aware{'' if DELTA == 0.2 else '_d' + str(DELTA)}.csv", index=False)
