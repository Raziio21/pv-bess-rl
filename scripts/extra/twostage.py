"""Two-stage day-ahead bid with real-time recourse (added 2 Dec 2026).

The DA bid q for day D is chosen on D−1 by a scenario LP that anticipates penalty-aware RT re-dispatch:
  max (1/S) Σ_s Σ_t [ q_t a_st + y_st r_st + (sp_st − sn_st) a_st − β1 |a_st| (sp_st + sn_st) − δ (c_st + d_st) ] dt
  pv_st − u_st − c_st + d_st − q_t = y_st + sp_st − sn_st,  |y_st| ≤ b_t,  battery limits.
Scenario s = 1..7: DA price of day D−s, RT price = that DA price plus the RT−DA deviation of day D−s−2, PV = forecast
for D plus the PV forecast error of day D−s−1 (all known at the bid gate on D−1 morning, given the 24-hour lag of RT prices; RT prices before 2026 are missing, so the first January days use zero deviation). The band
b_t = Δ·max(q̂_t, 0.2·Pcap) uses the base plan's cleared quantity q̂ so the LP stays linear; deviation beyond the band
earns the DA price in the bid LP, which approximates the monthly claw-back, and the exact claw-back is charged afterwards. Each day starts from the scenario-mean end-of-day state of charge of the
previous bid. Execution: the same penalty-aware RT MPC as penalty_aware.py (E6), now around the two-stage bid, through twosettle.run.
Evaluation charges every run the exact hourly deviation charge and the monthly claw-back, net of those of the
plant without a battery. Plant A, no CfD, main sample. Writes results/twostage[_dX].csv.
Usage: python twostage.py ROOT [DELTA]
"""
import sys, pathlib, time, numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
ROOT = sys.argv[1]; DELTA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
import exp
from pvbess import EnvParams, BatteryParams, baselines, twosettle
from pvbess.baselines import _prep, _rollout
from pvbess.battery import Battery
from pvbess.env import default_sell_rule, dispatch_step

ep = EnvParams(); bp = BatteryParams()
df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.0, ep=ep)
lo, hi = df.index.searchsorted(pd.Timestamp("2026-01-01")), df.index.searchsorted(pd.Timestamp("2026-09-17"))
d = df.iloc[lo:hi]; P, V = P[lo:hi], V[lo:hi]
yrs = len(d) / 8760; dt = ep.dt_hours; PCAP = ep.grid_limit_mw; S = 7
p_rt, p_da = d["price"].to_numpy(float), d["price_da"].to_numpy(float)
pv, pvf = d["pv_mw"].to_numpy(float), d["pv_fcst"].to_numpy(float)
# full history before the sample is used for the first days' scenarios
H_da, H_rt = df["price_da"].to_numpy(float), df["price"].to_numpy(float)
H_pv, H_pvf = df["pv_mw"].to_numpy(float), df["pv_fcst"].to_numpy(float)

nb_ts = twosettle.run(d, bp, ep, "naive", with_battery=False)
plan = twosettle.run(d, bp, ep, "naive")
q_base = plan["q_da"].to_numpy(float) / dt
net = lambda r: float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())

class TwoStage:
    """Variables: q (24), then per scenario c, d, u, e, y, sp, sn (24 each), with x − q = y + sp − sn, |y| ≤ b.
    Deviation within the band settles at the RT price; deviation beyond it earns the DA price, because the claw-back
    takes the RT−DA gain on it, and costs β1·|a| per MWh. This removes the incentive to bid for the RT−DA spread
    beyond the band."""
    def __init__(self, n=24):
        self.n = n; I = sparse.identity(n, format="csr"); Z = sparse.csr_matrix((n, n))
        shift = sparse.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
        dyn = sparse.hstack([-bp.eta_charge * dt * I, dt / bp.eta_discharge * I, Z, I - shift, Z, Z, Z])
        bal = sparse.hstack([-I, I, -I, Z, -I, -I, I])                       # pv − u − c + d − q − y − sp + sn = 0
        blk_eq = sparse.vstack([dyn, bal]); qeq = sparse.vstack([sparse.csr_matrix((n, n)), -I])
        blk_ub = sparse.vstack([sparse.hstack([-I, I, -I, Z, Z, Z, Z]),       # x ≤ limit
                                sparse.hstack([I, Z, I, Z, Z, Z, Z])])        # c + u ≤ pv
        self.A_eq = sparse.hstack([sparse.vstack([qeq] * S), sparse.block_diag([blk_eq] * S)], format="csr")
        self.A_ub = sparse.hstack([sparse.csr_matrix((2 * n * S, n)), sparse.block_diag([blk_ub] * S)], format="csr")
    def solve(self, a, r, pvs, band, beta, soc0, pmax=None):
        pmax = bp.power_mw if pmax is None else pmax
        n = self.n; cost = [-a.mean(0) * dt]; b_ub = []; b_eq = []; bounds = [(0.0, PCAP)] * n
        for s in range(S):
            pen = beta * np.abs(a[s])
            cost.append(np.concatenate([np.full(n, bp.deg_cost_per_mwh), np.full(n, bp.deg_cost_per_mwh), np.zeros(n), np.zeros(n),
                                        -r[s], -(a[s] - pen), a[s] + pen]) * dt / S)
            b_ub.append(np.concatenate([PCAP - pvs[s], pvs[s]]))
            e0 = np.zeros(n); e0[0] = soc0 * bp.energy_mwh; b_eq.append(np.concatenate([e0, -pvs[s]]))
            bounds += [(0, pmax)] * (2 * n) + [(0, float(x)) for x in pvs[s]] + \
                      [(bp.soc_min * bp.energy_mwh, bp.soc_max * bp.energy_mwh)] * n + [(-float(b), float(b)) for b in band] + [(0, None)] * (2 * n)
        res = linprog(np.concatenate(cost), A_ub=self.A_ub, b_ub=np.concatenate(b_ub), A_eq=self.A_eq, b_eq=np.concatenate(b_eq),
                      bounds=bounds, method="highs")
        if not res.success: raise RuntimeError(res.message)
        x = res.x; e_end = [x[n + s * 7 * n + 3 * n + n - 1] for s in range(S)]
        return x[:n], float(np.mean(e_end)) / bp.energy_mwh

def two_stage_bid(beta, pmax=None):
    lp = TwoStage(); q = np.zeros(len(d)); soc = bp.soc_init
    for s0 in range(0, len(d), 24):
        g = lo + s0                                                  # index of hour 0 of day D in the full frame
        a, r, pvs = [], [], []
        for j in range(1, S + 1):
            dj, dj1, dj2 = max(g - 24 * j, 0), max(g - 24 * (j + 1), 0), max(g - 24 * (j + 2), 0)
            aa = H_da[dj:dj + 24]; dev = np.nan_to_num(H_rt[dj2:dj2 + 24] - H_da[dj2:dj2 + 24])   # no RT before 2026: zero deviation
            err = H_pv[dj1:dj1 + 24] - H_pvf[dj1:dj1 + 24]
            a.append(aa); r.append(aa + dev); pvs.append(np.clip(pvf[s0:s0 + 24] + err, 0, None))
        band = DELTA * np.maximum(q_base[s0:s0 + 24], 0.2 * PCAP)
        q[s0:s0 + 24], soc = lp.solve(np.array(a), np.array(r), np.array(pvs), band, beta, soc, pmax)
    return np.minimum(q, PCAP)

class PenLP:
    """RT horizon LP with deviation slack, as in penalty_aware.py."""
    def __init__(self, n):
        I = sparse.identity(n, format="csr"); Z = sparse.csr_matrix((n, n))
        shift = sparse.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr"); self.n = n
        self.A_eq = sparse.hstack([-bp.eta_charge * dt * I, dt / bp.eta_discharge * I, Z, I - shift, Z, Z], format="csr")
        self.A_ub = sparse.vstack([sparse.hstack([-I, I, -I, Z, Z, Z]), sparse.hstack([I, Z, I, Z, Z, Z]),
                                   sparse.hstack([-I, I, -I, Z, -I, Z]), sparse.hstack([I, -I, I, Z, Z, -I])], format="csr")
        self.eb = [(bp.soc_min * bp.energy_mwh, bp.soc_max * bp.energy_mwh)] * n
    def solve(self, v, pvh, q, band, pen, soc0):
        n = self.n
        cost = np.concatenate([(v + bp.deg_cost_per_mwh) * dt, (-v + bp.deg_cost_per_mwh) * dt, v * dt, np.zeros(n), pen * dt, pen * dt])
        b_eq = np.zeros(n); b_eq[0] = soc0 * bp.energy_mwh
        b_ub = np.concatenate([PCAP - pvh, pvh, q + band - pvh, band - q + pvh])
        bounds = [(0, bp.power_mw)] * (2 * n) + [(0, float(x)) for x in pvh] + self.eb + [(0, None)] * (2 * n)
        r = linprog(cost, A_ub=self.A_ub, b_ub=b_ub, A_eq=self.A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not r.success: raise RuntimeError(r.message)
        return r.x[:n], r.x[n:2 * n]

def redispatch(q_da, beta):
    dd = _prep(d); H = P.shape[1] + 1; lp = PenLP(H)
    f = dd["price_fcst"].to_numpy(float); pf = dd["premium_fcst"].to_numpy(float); n = len(dd)
    ahead = lambda arr, t: arr[np.minimum(np.arange(t, t + H), n - 1)]
    band_all = DELTA * np.maximum(q_da, 0.2 * PCAP)
    def policy(t, bat):
        c, dch = lp.solve(np.concatenate([[f[t]], P[t]]) + pf[t], np.concatenate([[pv[t]], V[t]]), ahead(q_da, t),
                          ahead(band_all, t), beta * np.abs(ahead(p_da, t)), bat.soc)
        return float(dch[0] - c[0]), default_sell_rule(f[t], pf[t])
    return _rollout(dd, bp, ep, policy)["p_bat_mw"].to_numpy()

def execute(q_da, actions):
    """Two-settlement execution around a given DA quantity, as in twosettle.run."""
    dd = _prep(d); prem, pf = dd["premium"].to_numpy(float), dd["premium_fcst"].to_numpy(float)
    bat = Battery(bp); rows = []
    for t in range(len(dd)):
        r = dispatch_step(pv[t], p_rt[t], prem[t], float(actions[t]), default_sell_rule(p_da[t], pf[t]), bat, ep)
        r["q_da"] = q_da[t] * dt; r["revenue"] = q_da[t] * dt * p_da[t] + (r["export_mw"] * dt - q_da[t] * dt) * p_rt[t]
        rows.append(r)
    return pd.DataFrame(rows, index=d.index)

def charges(r, beta):
    c = twosettle.deviation_costs(r, d, PCAP, DELTA)
    return net(r) - beta * c["penalty_per_beta"] - c["clawback"], c
rows = []
for beta in (0.1, 0.2, 0.5, 1.0):
    t0 = time.time()
    nb0, _ = charges(nb_ts, beta)                                   # plant without battery, base bid
    v3 = (charges(plan, beta)[0] - nb0) / yrs / 1e6
    r6 = twosettle.run(d, bp, ep, "naive", rt_actions=redispatch(q_base, beta)); g6, c6 = charges(r6, beta)
    # intermediate: plan on the seven-day mean DA price (the two-stage LP's own price information), penalty-aware re-dispatch
    nbm = twosettle.run(d, bp, ep, "mean7", with_battery=False); gnm, _ = charges(nbm, beta)
    qm = twosettle.run(d, bp, ep, "mean7")["q_da"].to_numpy(float) / dt
    rm = twosettle.run(d, bp, ep, "mean7", rt_actions=redispatch(qm, beta)); gm, _ = charges(rm, beta)
    qn = two_stage_bid(beta, pmax=0.0)                              # plant without battery, two-stage bid
    rn = twosettle.run(d, bp, ep, "naive", with_battery=False, q_override=qn); gn, cn = charges(rn, beta)
    q2 = two_stage_bid(beta)
    r7 = twosettle.run(d, bp, ep, "naive", rt_actions=redispatch(q2, beta), q_override=q2); g7, c7 = charges(r7, beta)
    M = lambda x: x / yrs / 1e6
    rows.append(dict(delta=DELTA, beta1=beta, E3_plan=v3, E6_base_bid_penalty_aware=M(g6 - nb0), E6m_mean7_bid_penalty_aware=M(gm - gnm),
                     E7_two_stage_vs_base_bid_plant=M(g7 - nb0), nb_two_stage_bid_gain=M(gn - nb0),
                     E7_battery_value_two_stage=M(g7 - gn),
                     F_E6=M(c6["penalty_per_beta"]), F_E7=M(c7["penalty_per_beta"]), F_nb_two_stage=M(cn["penalty_per_beta"]),
                     clawback_E7=M(c7["clawback"]), bid_shift_mwh_yr=float(np.abs(q2 - q_base).sum() * dt / yrs)))
    print(pd.DataFrame(rows).round(3).to_string(index=False), f"{time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(REPO / f"results/twostage{'' if DELTA == 0.2 else '_d' + str(DELTA)}.csv", index=False)
print("DONE")
