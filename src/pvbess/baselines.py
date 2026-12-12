"""基线策略：无储能、分位数规则、滚动优化（MPC）、完美预见线性规划（理论上界）。

所有策略都通过 env.dispatch_step 记账。非完美预见的策略只使用
price_fcst 和 premium_fcst 做决策。
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .battery import Battery, BatteryParams
from .env import EnvParams, default_sell_rule, dispatch_step


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ("premium", "premium_fcst"):
        if c not in d.columns:
            d[c] = 0.0
    return d


def _rollout(df, bp: BatteryParams, ep: EnvParams, policy) -> pd.DataFrame:
    """policy(t, bat) -> (电池功率指令, 光伏是否上网)"""
    d = _prep(df)
    bat = Battery(bp)
    pv, price, prem = d["pv_mw"].to_numpy(float), d["price"].to_numpy(float), d["premium"].to_numpy(float)
    rows = []
    for t in range(len(d)):
        p_cmd, sell = policy(t, bat)
        rows.append(dispatch_step(pv[t], price[t], prem[t], p_cmd, sell, bat, ep))
    return pd.DataFrame(rows, index=df.index)


def no_battery(df, bp: BatteryParams, ep: EnvParams, sell_mode: str = "economic") -> pd.DataFrame:
    """sell_mode: economic（预测价+预测溢价≥0 才上网）| always（始终上网）| price_only（只看预测价）"""
    d = _prep(df)
    f, pf = d["price_fcst"].to_numpy(float), d["premium_fcst"].to_numpy(float)

    def policy(t, bat):
        if sell_mode == "always":
            return 0.0, True
        if sell_mode == "price_only":
            return 0.0, f[t] >= 0
        return 0.0, default_sell_rule(f[t], pf[t])

    return _rollout(d, bp, ep, policy)


def no_battery_perfect(df, bp: BatteryParams, ep: EnvParams) -> pd.DataFrame:
    """No battery, curtailment timed with the realised price and premium (export only when p + premium >= 0).

    This is the like-for-like benchmark for perfect_foresight: both know the realised prices, so their difference
    is the value of the battery alone and excludes the value of timing curtailment perfectly, which needs no battery."""
    d = _prep(df)
    return no_battery(d.assign(price_fcst=d["price"], premium_fcst=d["premium"]), bp, ep)


def pf_gain(pf: pd.DataFrame) -> float:
    """Battery value under perfect foresight: net revenue over the no-battery plant with the same information."""
    return float((pf["revenue"] + pf["cfd_accrual"] - pf["deg_cost"] - pf["nb_net"]).sum())


def rule_based(df, bp: BatteryParams, ep: EnvParams, lo_q=0.25, hi_q=0.75) -> pd.DataFrame:
    """按日内预测价分位数：低价充、高价放。"""
    d = _prep(df)
    steps_per_day = int(round(24 / ep.dt_hours))
    f, pf = d["price_fcst"].to_numpy(float), d["premium_fcst"].to_numpy(float)
    day = np.arange(len(d)) // steps_per_day
    lo = pd.Series(f).groupby(day).transform(lambda x: x.quantile(lo_q)).to_numpy()
    hi = pd.Series(f).groupby(day).transform(lambda x: x.quantile(hi_q)).to_numpy()

    def policy(t, bat):
        sell = default_sell_rule(f[t], pf[t])
        if f[t] <= lo[t]:
            return -bp.power_mw, sell
        if f[t] >= hi[t]:
            return bp.power_mw, sell
        return 0.0, sell

    return _rollout(d, bp, ep, policy)


class _LP:
    """长度为 n 的调度线性规划，矩阵只建一次，反复求解时只换系数。

    变量（每步）：c 充电、d 放电、u 弃光、e 步末电量。
    max Σ v_pv·(pv − u − c) + v_dis·d − deg·(c + d)   （乘 dt）
    v_pv 是光伏直接上网每 MWh 的价值，v_dis 是放电每 MWh 的价值。
    """

    def __init__(self, n: int, bp: BatteryParams, ep: EnvParams):
        self.n, self.bp, self.ep = n, bp, ep
        dt = ep.dt_hours
        I = sparse.identity(n, format="csr")
        Z = sparse.csr_matrix((n, n))
        shift = sparse.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
        self.A_eq = sparse.hstack([-bp.eta_charge * dt * I, dt / bp.eta_discharge * I, Z, I - shift],
                                  format="csr")
        rows = [sparse.hstack([-I, I, -I, Z])]                  # pv − u − c + d ≤ limit
        if not ep.allow_grid_charging:
            rows.append(sparse.hstack([I, Z, I, Z]))            # c + u ≤ pv
        else:
            rows.append(sparse.hstack([I, -I, I, Z]))           # c − d − pv + u ≤ limit
        self.A_ub = sparse.vstack(rows, format="csr")
        self.e_bounds = [(bp.soc_min * bp.energy_mwh, bp.soc_max * bp.energy_mwh)] * n

    def solve(self, v_pv, v_dis, pv, soc0: float):
        n, bp, ep, dt = self.n, self.bp, self.ep, self.ep.dt_hours
        cost = np.concatenate([(v_pv + bp.deg_cost_per_mwh) * dt,
                               (-v_dis + bp.deg_cost_per_mwh) * dt,
                               v_pv * dt, np.zeros(n)])
        b_eq = np.zeros(n)
        b_eq[0] = soc0 * bp.energy_mwh
        if not ep.allow_grid_charging:
            b_ub = np.concatenate([ep.grid_limit_mw - pv, pv])
        else:
            b_ub = np.concatenate([ep.grid_limit_mw - pv, ep.grid_limit_mw + pv])
        bounds = ([(0, bp.power_mw)] * n + [(0, bp.power_mw)] * n
                  + [(0, float(x)) for x in pv] + self.e_bounds)
        res = linprog(cost, A_ub=self.A_ub, b_ub=b_ub, A_eq=self.A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"LP 求解失败: {res.message}")
        x = res.x
        return x[:n], x[n:2 * n], x[2 * n:3 * n], x[3 * n:]


def perfect_foresight(df, bp: BatteryParams, ep: EnvParams) -> pd.DataFrame:
    """已知全部实际价格、出力和当月溢价，给出收益上界。"""
    d = _prep(df)
    n, dt = len(d), ep.dt_hours
    price, pv, prem = (d[c].to_numpy(float) for c in ("price", "pv_mw", "premium"))
    v_pv = price + prem
    v_dis = price + float(ep.bess_export_counts) * prem
    c, dch, u, e = _LP(n, bp, ep).solve(v_pv, v_dis, pv, bp.soc_init)
    pv_export = pv - u - c
    export = pv_export + dch
    counted = pv_export + float(ep.bess_export_counts) * (export - pv_export)
    nbp = no_battery_perfect(df, bp, ep)
    return pd.DataFrame({
        "nb_net": (nbp["revenue"] + nbp["cfd_accrual"] - nbp["deg_cost"]).to_numpy(),
        "nb_counted_export_mw": nbp["counted_export_mw"].to_numpy(),
        "export_mw": export, "pv_export_mw": pv_export, "counted_export_mw": counted,
        "p_bat_mw": dch - c, "curtail_mw": u,
        "revenue": export * price * dt, "cfd_accrual": counted * prem * dt,
        "deg_cost": (c + dch) * dt * bp.deg_cost_per_mwh, "soc": e / bp.energy_mwh,
        "neg_price_export_mwh": np.where(price < 0, pv_export * dt, 0.0),
    }, index=df.index)


def mpc(df, bp: BatteryParams, ep: EnvParams, P=None, V=None, now_col: str = "price_fcst") -> pd.DataFrame:
    """滚动优化：每步用可见的预测求解未来窗口的线性规划，只执行第一步。

    P、V 是 data.build_lookahead 给出的 n×H 矩阵（未来 1..H 小时的价格预测和光伏预测），
    与 RL 环境的观测完全同源。不传时在 df 上现算。
    当前时刻用 price_fcst（当日日前价）和实际出力 pv_mw；溢价用 premium_fcst。
    """
    from .data import build_lookahead
    d = _prep(df)
    if "price_da" not in d.columns:
        d["price_da"] = d["price_fcst"]
    if P is None or V is None:
        P, V = build_lookahead(d, int(round(ep.lookahead_hours / ep.dt_hours)))
    H = P.shape[1] + 1
    f, pf, pv = (d[c].to_numpy(float) for c in ("price_fcst", "premium_fcst", "pv_mw"))
    fnow = d[now_col].to_numpy(float)       # 当前小时的价格预测（可传入修正后的列）
    lp = _LP(H, bp, ep)
    k = float(ep.bess_export_counts)

    def policy(t, bat):
        pr = np.concatenate([[fnow[t]], P[t]])
        pvh = np.concatenate([[pv[t]], V[t]])
        c, dch, u, e = lp.solve(pr + pf[t], pr + k * pf[t], pvh, bat.soc)
        return float(dch[0] - c[0]), default_sell_rule(f[t], pf[t])

    return _rollout(d, bp, ep, policy)


def summarize(res: pd.DataFrame, df: pd.DataFrame, bp: BatteryParams, dt: float) -> dict:
    thru = res["p_bat_mw"].abs().sum() * dt
    pv_e = df["pv_mw"].sum() * dt
    spot, cfd, deg = (float(res[c].sum()) for c in ("revenue", "cfd_accrual", "deg_cost"))
    return {
        "spot_revenue": spot, "cfd": cfd, "deg_cost": deg, "net": spot + cfd - deg,
        "curtail_pct": float(100 * res["curtail_mw"].sum() * dt / max(pv_e, 1e-9)),
        "neg_export_pct": float(100 * res["neg_price_export_mwh"].sum() / max(pv_e, 1e-9)),
        "eq_cycles": float(thru / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min))),
    }
