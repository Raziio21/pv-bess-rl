"""主结果（入市后 2025-11 ~ 2026-04）：按结算方式区分电站类型。

A、B（110 kV 及以上集中式）：报量报价，日前/实时两部制结算（316 号 4.1）。
C（110 kV 以下分布式）：价格接受者，按节点实时价结算（316 号 4.2）。
同时给出 A、B 若按"全电量实时价"结算的结果，作为与旧模型的对照。

用法：python scripts/two_settlement.py 数据根目录 [node_scale]
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp
from pvbess import baselines, twosettle

root = sys.argv[1]
node = len(sys.argv) > 2 and sys.argv[2] == "node_scale"
LO, HI = "2025-11-01", "2026-05-01"
rows, devs = [], []
for plant in "ABC":
    df, P, V, split, bp, ep = exp.prepare(root, plant=plant, node_scale=node)
    lo, hi = df.index.get_loc(pd.Timestamp(LO)), len(df)
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    res = {}
    rt = exp.eval_baselines(df, P, V, lo, hi, bp, ep); rt.pop("规则")
    for k, r in rt.items():
        res[("实时单一价", k)] = r
    if plant in "AB":
        res[("两部制", "无储能")] = twosettle.run(d, bp, ep, "naive", with_battery=False)
        for m, name in (("naive", "日前计划（前一日价）"), ("week", "日前计划（前一日+前一周均价）"),
                        ("perfect", "日前计划（日前价完美预见）")):
            res[("两部制", name)] = twosettle.run(d, bp, ep, m)
        act = rt["MPC+预测"]["p_bat_mw"].to_numpy()
        res[("两部制", "日前计划 + 实时按 MPC+预测 重调度")] = twosettle.run(d, bp, ep, "naive", rt_actions=act)
    for (mode, k), r in res.items():
        net = (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum()
        rows.append(dict(plant=plant, mode=mode, strategy=k, net=net / yrs, cfd=r["cfd_accrual"].sum() / yrs,
                         deg=r["deg_cost"].sum() / yrs, pf_base=(r["nb_net"].sum() / yrs if k == "完美预见" else np.nan),
                         curtail_pct=100 * r["curtail_mw"].sum() / d["pv_mw"].sum(),
                         eq_cycles=r["p_bat_mw"].abs().sum() / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs))
        if mode == "两部制":
            for delta in (0.1, 0.15, 0.2, 0.25, 0.3):
                c = twosettle.deviation_costs(r, d, ep.grid_limit_mw, delta)
                devs.append(dict(plant=plant, strategy=k, delta=delta, excess_mwh_yr=c["excess_mwh"] / yrs,
                                 excess_share_pct=100 * c["excess_mwh"] / max(r["export_mw"].sum(), 1e-9),
                                 penalty_per_beta_wan=c["penalty_per_beta"] / yrs / 1e4,
                                 clawback_wan=c["clawback"] / yrs / 1e4))
t = pd.DataFrame(rows)
base = t[t.strategy == "无储能"].set_index(["plant", "mode"])["net"]
# PF is measured against a no-battery plant with the same information (baselines.no_battery_perfect)
t["bess_gain"] = t.apply(lambda r: r.net - (r.pf_base if r.strategy == "完美预见" else base[(r.plant, r["mode"])]), axis=1)
t = t.drop(columns="pf_base")
t["bess_gross"] = t.bess_gain + t.deg
pf = t[(t["mode"] == "实时单一价") & (t.strategy == "完美预见")].set_index("plant")["bess_gain"]
t["pct_of_rt_pf"] = 100 * t.bess_gain / t.plant.map(pf)
dv = pd.DataFrame(devs)
tag = "_node" if node else ""
out = pathlib.Path(__file__).parents[1] / "results"
t.to_csv(out / f"main_results{tag}.csv", index=False, encoding="utf-8-sig")
dv.to_csv(out / f"deviation_costs{tag}.csv", index=False, encoding="utf-8-sig")
s = t.copy()
for c in ("net", "cfd", "bess_gain", "bess_gross", "deg"):
    s[c] = (s[c] / 1e4).round(0)
pd.set_option("display.width", 250)
print(s.round(1).to_string(index=False))
print(dv.round(1).to_string(index=False))
