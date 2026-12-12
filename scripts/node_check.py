"""三个候选节点（2026-10-23 至 11-21，第三方公开图表，口径疑为实时）上的储能价值。

A 类电站（无机制电价），价格接受者；出力用湛江 ERA5（三个节点统一，用来隔离价格差异）。
可实施策略：MPC，以前一日同时段节点价作预测（实时价次日可见）。上界：完美预见。
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from pvbess import baselines, data
from pvbess.battery import BatteryParams
from pvbess.env import EnvParams
from pvbess.pvmodel import ac_power_mw
from pvbess.data import _align

root = pathlib.Path(sys.argv[1])
n = pd.read_csv(root / "data/raw/haolang/gd_three_nodes_20261023_20261121.csv")
n.index = pd.to_datetime(n["date"] + " " + n["hour_label_website"])
N = n.pivot_table(index=n.index, columns="node_name_website", values="lmp_cny_mwh_as_published")
N = N.loc[:"2026-11-18 23:00"]                  # ERA5 在 11-19 08:00 之后尚未发布
w = pd.read_csv(root / "data/raw/openmeteo/zhanjiang.csv", parse_dates=["time"]).set_index("time").reindex(N.index)
pv = _align(ac_power_mw(N.index, w.ghi_era5.fillna(0), w.temp_era5.ffill(), w.wind_era5.ffill(), 21.27, 110.36, ac_mw=100))
pvf = _align(ac_power_mw(N.index, w.ghi_fc_d2, w.temp_fc_d1, w.wind_fc_d1, 21.27, 110.36, ac_mw=100))
bp, ep = BatteryParams(), EnvParams()
rows = []
for node in N.columns:
    p = N[node]
    df = pd.DataFrame({"price": p, "price_da": p.shift(24).bfill(), "pv_mw": pv, "pv_fcst": pvf,
                       "premium": 0.0, "premium_fcst": 0.0, "ref_weight": pvf}, index=N.index)
    df["price_fcst"] = df["price_da"]
    d = df.iloc[24:]                                  # 第一天没有前一日价，作预热
    P, V = data.build_lookahead(d, 24, da_publish_hour=0)
    nb = baselines.no_battery(d, bp, ep)
    mp = baselines.mpc(d, bp, ep, P, V)
    pf = baselines.perfect_foresight(d, bp, ep)
    f = lambda r: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum()
    days = len(d) / 24
    rows.append(dict(node=node, mean_price=p.mean(), pv_weighted=(p * pv).sum() / pv.sum(),
                     no_batt_wan_per_30d=f(nb) / days * 30 / 1e4, curtail_pct=100 * nb["curtail_mw"].sum() / d["pv_mw"].sum(),
                     mpc_gain_wan_per_30d=(f(mp) - f(nb)) / days * 30 / 1e4,
                     pf_gain_wan_per_30d=baselines.pf_gain(pf) / days * 30 / 1e4))
t = pd.DataFrame(rows)
t["pv_ratio"] = t.pv_weighted / t.mean_price
t["mpc_share_pct"] = 100 * t.mpc_gain_wan_per_30d / t.pf_gain_wan_per_30d
t.to_csv(pathlib.Path(__file__).parents[1] / "results/node_check.csv", index=False, encoding="utf-8-sig")
print(t.round(2).to_string(index=False))
