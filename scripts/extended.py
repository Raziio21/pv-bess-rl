"""延长样本：全省节点参考价，2026-01-01 至 2026-09-16（实时价连续的最长区间，259 天）。

输出 results/extended_results.csv（策略汇总）、extended_monthly.csv（逐月储能增收）、
investment_extended.csv。MPC+预测 在该样本不可用（缺边界预测），不报告。
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp
from pvbess import twosettle

root = sys.argv[1]
LO, HI = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-17")
OUT = pathlib.Path(__file__).parents[1] / "results"
rows, monthly, devs = [], [], []
for plant in "ABC":
    df, P, V, split, bp, ep = exp.prepare(root, plant=plant, price_source="ext")
    lo, hi = df.index.get_loc(LO), df.index.get_loc(HI)
    d = df.iloc[lo:hi]; yrs = len(d) / 8760
    assert d[["price", "price_da", "premium", "premium_fcst"]].notna().all().all()
    rt = exp.eval_baselines(df, P, V, lo, hi, bp, ep)
    rt.pop("规则"); rt.pop("MPC+预测")
    res = {("实时单一价", k): r for k, r in rt.items()}
    if plant in "AB":
        res[("两部制", "无储能")] = twosettle.run(d, bp, ep, "naive", with_battery=False)
        for m, name in (("naive", "日前计划（前一日价）"), ("week", "日前计划（前一日+前一周均价）"),
                        ("perfect", "日前计划（日前价完美预见）")):
            res[("两部制", name)] = twosettle.run(d, bp, ep, m)
        res[("两部制", "日前计划 + 实时按 MPC 重调度")] = twosettle.run(d, bp, ep, "naive", rt_actions=rt["MPC"]["p_bat_mw"].to_numpy())
    base = {}
    for (mode, k), r in res.items():
        net = r["revenue"] + r["cfd_accrual"] - r["deg_cost"]
        if k == "无储能":
            base[mode] = net
    for (mode, k), r in res.items():
        net = r["revenue"] + r["cfd_accrual"] - r["deg_cost"]
        gain = net - (r["nb_net"] if k == "完美预见" else base[mode])     # PF against a no-battery plant with the same information
        rows.append(dict(plant=plant, mode=mode, strategy=k, net=net.sum() / yrs, cfd=r["cfd_accrual"].sum() / yrs,
                         deg=r["deg_cost"].sum() / yrs, bess_gain=gain.sum() / yrs,
                         curtail_pct=100 * r["curtail_mw"].sum() / d["pv_mw"].sum(),
                         eq_cycles=r["p_bat_mw"].abs().sum() / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs))
        if k != "无储能":
            mg = gain.groupby(d.index.to_period("M")).sum()
            for m, v in mg.items():
                monthly.append(dict(plant=plant, mode=mode, strategy=k, month=str(m), gain=v))
        if mode == "两部制":
            for delta in (0.1, 0.15, 0.2, 0.25, 0.3):
                c = twosettle.deviation_costs(r, d, ep.grid_limit_mw, delta)
                devs.append(dict(plant=plant, strategy=k, delta=delta,
                                 excess_share_pct=100 * c["excess_mwh"] / max(r["export_mw"].sum(), 1e-9),
                                 penalty_per_beta_wan=c["penalty_per_beta"] / yrs / 1e4, clawback_wan=c["clawback"] / yrs / 1e4))
t = pd.DataFrame(rows)
t["bess_gross"] = t.bess_gain + t.deg
pf = t[(t["mode"] == "实时单一价") & (t.strategy == "完美预见")].set_index("plant")["bess_gain"]
t["pct_of_rt_pf"] = 100 * t.bess_gain / t.plant.map(pf)
t.to_csv(OUT / "extended_results.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(monthly).to_csv(OUT / "extended_monthly.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(devs).to_csv(OUT / "extended_deviation.csv", index=False, encoding="utf-8-sig")
sys.argv = [sys.argv[0], root]
import robustness as R
inv = R.investment(t.assign(group="延长样本", scenario=t.plant + " " + t["mode"], power_mw=20.0, energy_mwh=40.0))
inv.to_csv(OUT / "investment_extended.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
s = t.copy()
for c in ("net", "cfd", "bess_gain", "bess_gross"):
    s[c] = (s[c] / 1e4).round(0)
print(s.round(1).to_string(index=False))
print(inv[["scenario", "strategy", "gross_wan", "payback_yr", "irr_pct", "breakeven_capex_kwh", "irr_with_capacity_pct"]].round(1).to_string(index=False))
m = pd.DataFrame(monthly)
print(m[m.strategy.isin(["MPC", "完美预见", "日前计划（前一日+前一周均价）"])].pivot_table(index="month", columns=["plant", "mode", "strategy"], values="gain").div(1e4).round(1).to_string())
