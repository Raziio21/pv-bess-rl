"""论文与复现手册用的汇总表（全部从已有结果或小规模重算得到）。

输出（results/）：
  theory_check.csv          理论楔子 (1−ηk)·π·C 与全因子模拟差值的对照
  cashflow_A_MPC.csv        电站 A、价格接受者、MPC 的逐年现金流（主样本）
  investment_sensitivity.csv 寿命 × 折现率 × 系统造价 × 收益年衰减 的 NPV / IRR / 盈亏平衡造价
  annualisation.csv         不同年化方法下的年毛增益
  deg_consistency.csv       调度中的退化影子价格 20 / 60 元/MWh 对毛增益、循环和寿命的影响
  agg15.csv                 小时 vs 15 分钟偏差考核基数的聚合误差示意
用法：python scripts/tables.py 数据根目录
"""
import sys, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "src"))
ROOT = sys.argv[1]
OUT = HERE.parents[0] / "results"
from pvbess import economics, BatteryParams, EnvParams, baselines, twosettle
import exp

ETA = BatteryParams().eta_charge * BatteryParams().eta_discharge   # 往返效率

# ---------- 1. 理论楔子对照 ----------
f = pd.read_csv(OUT / "factorial_ext.csv")
rows = []
for (mode, strat), g in f.groupby(["mode", "strategy"]):
    if strat == "无储能":
        continue
    off = g[g.cfd == "off"]
    if off.empty:
        continue
    v0, c0 = off.bess_value_wan.iloc[0], off.pv_charged_mwh_yr.iloc[0]
    for _, r in g[g.cfd == "on"].iterrows():
        wedge = (1 - ETA * r.k) * r.mean_premium                    # 元/MWh 充电
        rows.append(dict(mode=mode, strategy=strat, k=int(r.k), ratio=r.ratio, premium=r.mean_premium,
                         wedge_yuan_per_mwh=wedge, sim_delta_wan=r.bess_value_wan - v0,
                         pred_at_off_dispatch_wan=-wedge * c0 / 1e4,
                         pred_at_on_dispatch_wan=-wedge * r.pv_charged_mwh_yr / 1e4))
th = pd.DataFrame(rows)
th.to_csv(OUT / "theory_check.csv", index=False, encoding="utf-8-sig")
print(th.round(1).to_string(index=False))

# ---------- 2. 现金流与投资敏感性 ----------
ext = pd.read_csv(OUT / "extended_results.csv")
row = ext[(ext.plant == "A") & (ext["mode"] == "实时单一价") & (ext.strategy == "MPC")].iloc[0]
gross, cyc = float(row.bess_gross), float(row.eq_cycles)
E_KWH, P_KW = 40_000, 20_000


def cash(capex_kwh=800, rate=0.06, life=15, opex=0.015, decay=0.0, gross=gross):
    capex = capex_kwh * E_KWH
    rev = gross * (1 - decay) ** np.arange(life)
    cf = np.concatenate([[-capex], rev - opex * capex])
    disc = (1 + rate) ** -np.arange(life + 1)
    pv_rev = (rev * disc[1:]).sum()
    ann = disc[1:].sum()
    be = pv_rev / (1 + opex * ann) / E_KWH
    cum = np.cumsum(cf); dcum = np.cumsum(cf * disc)
    pb = next((i for i, x in enumerate(cum) if x >= 0), None)
    dpb = next((i for i, x in enumerate(dcum) if x >= 0), None)
    return cf, disc, dict(npv_wan=economics.npv(rate, cf) / 1e4, irr_pct=100 * economics.irr(cf),
                          breakeven_capex_kwh=be, payback_yr=pb, disc_payback_yr=dpb)


cf, disc, _ = cash()
capex = 800 * E_KWH
yr = np.arange(16)
pd.DataFrame({"year": yr, "capex_wan": np.r_[-capex, np.zeros(15)] / 1e4,
              "gross_gain_wan": np.r_[0, np.full(15, gross)] / 1e4,
              "om_wan": np.r_[0, np.full(15, -0.015 * capex)] / 1e4,
              "net_cf_wan": cf / 1e4, "cum_cf_wan": np.cumsum(cf) / 1e4,
              "disc_factor": disc, "disc_cum_cf_wan": np.cumsum(cf * disc) / 1e4}
             ).to_csv(OUT / "cashflow_A_MPC.csv", index=False, encoding="utf-8-sig")
sens = []
for life in (10, 15, 20):
    for rate in (0.04, 0.06, 0.08):
        for ck in (600, 800, 1000, 1200):
            for decay in (0.0, 0.02):
                sens.append(dict(life=life, rate=rate, capex_kwh=ck, rev_decay=decay, **cash(ck, rate, life, decay=decay)[2]))
pd.DataFrame(sens).to_csv(OUT / "investment_sensitivity.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 年化方法 ----------
m = pd.read_csv(OUT / "extended_monthly.csv")
m = m[(m.plant == "A") & (m["mode"] == "实时单一价") & (m.strategy == "MPC")].set_index("month")["gain"]
days = pd.Series({p: (16 if p == "2026-09" else pd.Period(p).days_in_month) for p in m.index})
daily = m / days
winter = daily[["2026-01", "2026-02", "2026-03", "2026-04"]].mean()
summer = daily[["2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]].mean()
obs_days = days.sum()
ann = pd.DataFrame([
    dict(method="样本期按天数线性外推（365/259）", net_gain_wan=m.sum() / obs_days * 365 / 1e4),
    dict(method="缺失的 9-17 至 12-31 按冬春日均补", net_gain_wan=(m.sum() + winter * (365 - obs_days)) / 1e4),
    dict(method="缺失的 9-17 至 12-31 按夏季日均补", net_gain_wan=(m.sum() + summer * (365 - obs_days)) / 1e4),
    dict(method="样本期实际（259 天，不年化）", net_gain_wan=m.sum() / 1e4)])
ann.to_csv(OUT / "annualisation.csv", index=False, encoding="utf-8-sig")
print(ann.round(1).to_string(index=False))

# ---------- 4. 退化影子价格一致性 ----------
LO, HI = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-17")
dc = []
for degc in (20.0, 60.0):
    bp = BatteryParams(deg_cost_per_mwh=degc)
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext", bp=bp)
    lo, hi = df.index.searchsorted(LO), df.index.searchsorted(HI)
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    nb = baselines.no_battery(d, bp, ep); r = baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi])
    g = ((r.revenue - nb.revenue).sum()) / yrs
    c = r.p_bat_mw.abs().sum() / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs
    life = min(15, int(6000 // c))
    dc.append(dict(deg_shadow=degc, gross_wan=g / 1e4, eq_cycles=c, life_yr=life,
                   breakeven_capex_kwh=cash(gross=g, life=life)[2]["breakeven_capex_kwh"]))
pd.DataFrame(dc).to_csv(OUT / "deg_consistency.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(dc).round(1).to_string(index=False))

# ---------- 5. 15 分钟聚合误差示意 ----------
df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext")
lo, hi = df.index.searchsorted(LO), df.index.searchsorted(HI)
d = df.iloc[lo:hi]
r = twosettle.run(d, bp, ep, "naive")
q, qd, pda = r.export_mw.to_numpy(), r.q_da.to_numpy(), np.abs(d.price_da.to_numpy())
cap, delta = ep.grid_limit_mw, 0.2
def F(qq, qqd, p, h):
    ref = np.maximum(qq, 0); den = np.where(ref >= 0.2 * cap, ref, 0.2 * cap)
    return (ref * np.maximum(np.abs(qq - qqd) / den - delta, 0) * h * p).sum()
F_h = F(q, qd, pda, 1.0)
rng = np.random.default_rng(0)
agg = [dict(sigma=0.0, F_ratio=1.0)]
for s in (0.05, 0.10, 0.20):
    vals = []
    for rep in range(20):
        e = rng.normal(0, s, (len(q), 4)); e -= e.mean(1, keepdims=True)       # 小时内零均值，小时电量不变
        q4 = np.clip(q[:, None] * (1 + e), 0, cap)
        vals.append(F(q4.ravel(), np.repeat(qd, 4), np.repeat(pda, 4), 0.25) / F_h)
    agg.append(dict(sigma=s, F_ratio=float(np.mean(vals))))
pd.DataFrame(agg).to_csv(OUT / "agg15.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(agg).round(3).to_string(index=False))
