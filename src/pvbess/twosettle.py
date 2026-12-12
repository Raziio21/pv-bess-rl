"""报量报价电站的日前/实时两部制结算（广东交易〔2025〕316 号 4.1）。

110 kV 及以上集中式新能源（本文 A、B 两类）须报量报价，全部参与日前和实时市场：
    电能量电费 = Σ Q_日前,t × P_日前,t + Σ (Q_上网,t − Q_日前,t) × P_实时,t
另有两项按《现货结算实施细则（2026 修订）》9.2.2.6、9.2.2.7 计算的费用，参数值未公开，这里做参数化：
    功率预测偏差考核：超出允许偏差率 δ 的偏差电量 × 日前价 × β（β 未知，报告"每单位 β 的成本"）
    日前实时偏差收益回收：超出 Δ×max(Q_上网, 0.2·P_cap) 的偏差电量 × (P_实时 − P_日前)，按月正负互抵，
    为正才回收。

日前申报：竞价日（D−1）上午申报 D 日 96 点曲线，此时 D 日日前价未知。可用的价格信息是 D−1 日的日前价
（D−2 日 18 点后公布）。本模块在每天用线性规划按"日前价预测 + 预测溢价"排出储能计划，
申报量 = 预测出力 − 计划充电 − 计划弃光 + 计划放电。实时按计划执行，光伏实际出力偏差在实时结算。
"""
import numpy as np
import pandas as pd

from .baselines import _LP, _prep
from .battery import Battery, BatteryParams
from .env import EnvParams, default_sell_rule, dispatch_step


def da_price_forecast(df: pd.DataFrame, method: str = "naive") -> np.ndarray:
    """竞价时可得的 D 日日前价预测。naive：D−1 日同时段日前价；perfect：D 日实际日前价（上界）；
    week：D−1 与 D−7 同时段均值。"""
    da = df["price_da"].to_numpy(float)
    if method == "perfect":
        return da.copy()
    lag1 = np.r_[da[:24], da[:-24]]
    if method == "naive":
        return lag1
    if method == "model":                  # 外部给出的预测列（竞价时可得信息训练的模型，见 scripts/da_forecast.py）
        return df["price_da_fc"].to_numpy(float)
    if method == "shape":                  # 上界分解：D 日实际日内形状 + D−1 日的日均水平（价差完美、水平用前一日）
        n = len(da); day = np.arange(n) // 24
        dm = np.array([da[day == j].mean() for j in range(day.max() + 1)])
        prev = np.r_[dm[:1], dm[:-1]]
        return da - dm[day] + prev[day]
    if method == "mean7":                  # 前 7 日同时段均值 = 对这 7 个价格情景的风险中性随机计划（收益对价格线性）
        L = [np.r_[np.tile(da[:24], j), da[:-24 * j]][: len(da)] for j in range(1, 8)]
        return np.mean(L, axis=0)
    if method == "week":
        lag7 = np.r_[np.tile(da[:24], 7), da[:-168]][: len(da)]
        return 0.5 * (lag1 + lag7)
    raise ValueError(method)


def _da_schedule(d: pd.DataFrame, bp: BatteryParams, ep: EnvParams, pfc: np.ndarray, with_battery: bool):
    """逐日求解日前计划。返回计划充电、放电、弃光（MW）。"""
    n = len(d)
    pvf = d["pv_fcst"].to_numpy(float)
    pf = d["premium_fcst"].to_numpy(float)
    k = float(ep.bess_export_counts)
    c = np.zeros(n); dch = np.zeros(n); u = np.zeros(n)
    days = d.index.normalize()
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    soc = bp.soc_init
    for i, s in enumerate(starts):
        e_ = starts[i + 1] if i + 1 < len(starts) else n
        h = e_ - s
        if not with_battery:
            sell = (pfc[s:e_] + pf[s:e_]) >= 0
            u[s:e_] = np.where(sell, np.maximum(pvf[s:e_] - ep.grid_limit_mw, 0), pvf[s:e_])
            continue
        lp = _LP(h, bp, ep)
        cc, dd, uu, ee = lp.solve(pfc[s:e_] + pf[s:e_], pfc[s:e_] + k * pf[s:e_], pvf[s:e_], soc)
        c[s:e_], dch[s:e_], u[s:e_] = cc, dd, uu
        soc = ee[-1] / bp.energy_mwh            # 计划日末电量作为下一天的起点（申报时只能依据计划）
    return c, dch, u


def run(df: pd.DataFrame, bp: BatteryParams, ep: EnvParams, price_method: str = "naive",
        with_battery: bool = True, rt_actions: np.ndarray | None = None, firm: float = 0.0,
        q_override: np.ndarray | None = None) -> pd.DataFrame:
    """rt_actions：给出时，实时按这组电池指令（MW，放电为正）执行，偏离日前计划；否则按日前计划执行。
    firm∈[0,1]：实时用电池补偿光伏预测误差的比例。电池指令 = 计划指令 + firm × (pv_fcst − pv_actual)，
    即光伏少发时多放（少充），多发时少放（多充），使上网电量贴近日前出清量。"""
    d = _prep(df)
    n, dt = len(d), ep.dt_hours
    pfc = da_price_forecast(d, price_method)
    c, dch, u = _da_schedule(d, bp, ep, pfc, with_battery)
    pvf = d["pv_fcst"].to_numpy(float)
    q_da = np.clip(pvf - u - c, 0, None) + dch            # 申报（出清）电量，MW·h
    q_da = np.minimum(q_da, ep.grid_limit_mw)
    if q_override is not None:                            # 外部给出的日前申报量（MW），如两阶段随机申报
        q_da = np.minimum(np.asarray(q_override, float), ep.grid_limit_mw)
    pv, p_rt, p_da = (d[col].to_numpy(float) for col in ("pv_mw", "price", "price_da"))
    prem, pf = d["premium"].to_numpy(float), d["premium_fcst"].to_numpy(float)
    bat = Battery(bp)
    rows = []
    for t in range(n):
        p_cmd = (dch[t] - c[t]) if rt_actions is None else float(rt_actions[t])
        if firm:
            p_cmd += firm * (pvf[t] - pv[t])
        sell = (u[t] < 1e-6) or default_sell_rule(p_da[t], pf[t])   # 实时：日前价已知，按日前价 + 预测溢价判断
        r = dispatch_step(pv[t], p_rt[t], prem[t], p_cmd, sell, bat, ep)
        q = r["export_mw"] * dt
        r["q_da"] = q_da[t] * dt
        r["revenue"] = q_da[t] * dt * p_da[t] + (q - q_da[t] * dt) * p_rt[t]
        rows.append(r)
    return pd.DataFrame(rows, index=df.index)


def deviation_costs(res: pd.DataFrame, df: pd.DataFrame, p_cap: float, delta: float,
                    exempt_curtailed: bool = True) -> dict:
    """按《广东电力现货市场结算实施细则（2026 年修订）》9.2.2.6–9.2.2.7 计算（小时分辨率，τ 取 1 h）。

    短期功率预测偏差考核（9.2.2.6）：
        偏差率 e = |P预测 − P参考| / P参考         （P参考 ≥ 0.2·Pcap）
                 = |P预测 − P参考| / (0.2·Pcap)     （P参考 <  0.2·Pcap）
        R = Σ P参考 × max(e − Δ短期, 0) × h × |LMP日前| × β1
    其中联合报价（新能源 + 配储）以日前出清计划 q_da 作为申报曲线，P参考 取实际上网功率；
    出力受限（弃电）时段初期不纳入考核；exempt_curtailed=False 时取消该豁免（敏感性）。
    日前实时偏差收益回收（9.2.2.7）：
        Q回收 = 偏差超出 Δ短期 × max(Q实际, 0.2·Pcap·1h) 的部分，× (P实时 − P日前)，按月正负互抵、取正。
    返回：
        excess_mwh        考核电量 Σ P参考·max(e−Δ,0)·h
        penalty_per_beta  Σ 考核电量 × |日前价|，乘以未公布的 β1 即为考核电费
        clawback          偏差收益回收电费
    """
    q, qd = res["export_mw"].to_numpy(float), res["q_da"].to_numpy(float)
    p_rt, p_da = df["price"].to_numpy(float), df["price_da"].to_numpy(float)
    curt = res["curtail_mw"].to_numpy(float) > 1e-6 if ("curtail_mw" in res and exempt_curtailed) else np.zeros(len(q), bool)
    dev = q - qd
    ref = np.maximum(q, 0.0)
    denom = np.where(ref >= 0.2 * p_cap, ref, 0.2 * p_cap)
    e = np.abs(dev) / denom
    excess = np.where(curt, 0.0, ref * np.maximum(e - delta, 0.0))
    band = delta * np.maximum(q, 0.2 * p_cap)
    rec = np.where(dev > 0, np.maximum(dev - band, 0), np.minimum(dev + band, 0))
    gain = pd.Series(rec * (p_rt - p_da), index=df.index)
    claw = gain.groupby(df.index.to_period("M")).sum().clip(lower=0).sum()
    return {"excess_mwh": float(excess.sum()),
            "penalty_per_beta": float((excess * np.abs(p_da)).sum()),
            "clawback": float(claw)}
