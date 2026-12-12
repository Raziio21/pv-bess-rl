"""在澳大利亚 NEM（NSW，2025 年）上检验"先预测再优化"是否仍然有效。

NEM 没有日前市场，所以这里是一个简化实验，不能与广东结果直接对比：
  - 只有储能（20 MW/40 MWh），可从电网充电，小时级（5 分钟价取小时均值）
  - 基础预测 = 昨日同一小时的价格（相当于广东实验里的"日前价"）
  - 修正预测 = 基础预测 + 按月滚动岭回归的偏差预测（特征：昨日同时段需求、昨日偏差、小时）
用法：python scripts/nem_check.py [仓库根目录]
"""
import dataclasses
import glob
import pathlib
import sys

import pandas as pd

from pvbess import BatteryParams, EnvParams, baselines, data, forecast

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
n = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(root / "data/raw/nem/*.csv")))])
n["t"] = pd.to_datetime(n["SETTLEMENTDATE"]) - pd.Timedelta(minutes=5)     # 区间结束时刻 → 开始时刻
h = n.set_index("t")[["RRP", "TOTALDEMAND"]].resample("h").mean().dropna()
h = h[h.index < "2026-01-01"]
df = pd.DataFrame({"price": h["RRP"], "pv_mw": 0.0}, index=h.index)
df["price_da"] = df["price"].shift(24).bfill()
df["price_fcst"] = df["price_da"]
df["netload_fcst"] = h["TOTALDEMAND"].shift(24).bfill()
df["wind_fcst"] = 0.0
df["newenergy_fcst"] = 0.0
df["ref_weight"] = 1.0
df["premium"] = 0.0
df["premium_fcst"] = 0.0
df = forecast.add_dev_forecast(df, clip=300.0)
df["price_now_corr"] = df["price_da"] + df["dev_pred_d0"]

bp = dataclasses.replace(BatteryParams(), deg_cost_per_mwh=12.0)            # 澳元/MWh
ep = dataclasses.replace(EnvParams(), allow_grid_charging=True, grid_limit_mw=20.0)
P, V = data.build_lookahead(df, 24, da_publish_hour=0)
Pc = data.build_lookahead(df, 24, da_publish_hour=0, corrected=True)[0]
lo = int((df.index < "2025-04-01").sum())
d = df.iloc[lo:]
yrs = len(d) / 8760
res = {
    "MPC（昨日同时段价）": baselines.mpc(d, bp, ep, P[lo:], V[lo:]),
    "MPC+预测": baselines.mpc(d, bp, ep, Pc[lo:], V[lo:], now_col="price_now_corr"),
    "完美预见": baselines.perfect_foresight(d, bp, ep),
}
rows = {k: baselines.summarize(r, d, bp, 1.0) for k, r in res.items()}
t = pd.DataFrame(rows).T[["net", "deg_cost", "eq_cycles"]] / yrs
t["pct_of_pf"] = 100 * t["net"] / t.loc["完美预见", "net"]
dev = d["price"] - d["price_da"]
print(f"NSW 2025-04..12，{len(d)} 小时；均价 {d.price.mean():.0f} 澳元/MWh，负电价小时 {100 * (d.price < 0).mean():.1f}%")
print(f"基础预测 MAE {dev.abs().mean():.1f} → 修正后 {(dev - d.dev_pred_d0).abs().mean():.1f}；"
      f"偏差预测相关系数 {dev.corr(d.dev_pred_d0):.2f}")
print((t.assign(net=(t.net / 1e4).round(1), deg_cost=(t.deg_cost / 1e4).round(1))
       .rename(columns={"net": "年净收入(万澳元)", "deg_cost": "退化成本(万澳元)"}).round(1)).to_string())
m = pd.DataFrame({k: (r["revenue"] - r["deg_cost"]).groupby(r.index.to_period("M")).sum() / 1e4 for k, r in res.items()})
print("各月净收入（万澳元）:\n" + m.round(1).to_string())
t.to_csv(root / "results" / "nem_check.csv", encoding="utf-8-sig")
