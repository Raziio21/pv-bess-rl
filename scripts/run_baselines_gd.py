"""广东真实数据上的基线对比：三类电站 × 四种策略。

用法：python scripts/run_baselines_gd.py [仓库根目录，默认当前目录]
输出：屏幕表格 + results/baselines_gd.csv
"""
import dataclasses
import pathlib
import sys

import pandas as pd

from pvbess import BatteryParams, EnvParams, baselines, settlement

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
g = root / "data/raw/gd_spot/gd_spot_dataset/data/market"
s = pd.read_csv(g / "legacy_settlement.csv")
s.index = pd.to_datetime(s["date"] + " " + s["hour_hhmm"])
f = pd.read_csv(g / "boundary_forecast_d1.csv")
f.index = pd.to_datetime(f["date"] + " " + f["hour_hhmm"])
base = pd.DataFrame({
    "price": s["real_time_price"], "price_fcst": s["day_ahead_price"],
    "pv_mw": 100.0 * f["pv_forecast_mw"] / f["pv_forecast_mw"].max(),
    "ref_weight": f["pv_forecast_mw"],
}).dropna()

# 三类电站（粤发改价格〔2025〕263 号及 2025 年首轮竞价结果）
PLANTS = {
    "A 新建集中式(不纳入机制)": dict(strike=0.0, ratio=0.0),
    "B 存量集中式(0.453, 50%)": dict(strike=453.0, ratio=0.5),
    "C 新建分布式(0.360, 80%)": dict(strike=360.0, ratio=0.8),
}
STRATS = [("无储能", baselines.no_battery), ("规则", baselines.rule_based),
          ("MPC", baselines.mpc), ("完美预见", baselines.perfect_foresight)]
CAPEX = 40.0 * 1000 * 800   # 40 MWh × 800 元/kWh


def run(period: str, d0: pd.DataFrame, plant: str, bp: BatteryParams, ep: EnvParams, tag: str = ""):
    d = settlement.add_premium(d0, **PLANTS[plant])
    yrs = len(d) / 8760
    rows = []
    for name, fn in STRATS:
        sm = baselines.summarize(fn(d, bp, ep), d, bp, ep.dt_hours)
        rows.append({"period": period, "plant": plant + tag, "strategy": name,
                     **{k: sm[k] / yrs for k in ("spot_revenue", "cfd", "deg_cost", "net", "eq_cycles")},
                     "curtail_pct": sm["curtail_pct"], "neg_export_pct": sm["neg_export_pct"]})
    t = pd.DataFrame(rows)
    base_net, pf_net = t.net.iloc[0], t.net.iloc[-1]
    t["bess_gain"] = t.net - base_net
    t["pct_of_pf"] = 100 * t.bess_gain / max(pf_net - base_net, 1e-9)
    t["payback_yr"] = (CAPEX / t.bess_gain).where(t.bess_gain > 0)
    return t


def main():
    bp, ep = BatteryParams(), EnvParams()
    post = base[base.index >= "2025-11-01"]
    out = [run("入市后 2025-11..2026-04", post, p, bp, ep) for p in PLANTS]
    out.append(run("全样本 2025-01..2026-04", base, "A 新建集中式(不纳入机制)", bp, ep))
    ep2 = dataclasses.replace(ep, bess_export_counts=False)
    out.append(run("入市后 2025-11..2026-04", post, "C 新建分布式(0.360, 80%)", bp, ep2, " 放电不计入机制"))
    bp0 = dataclasses.replace(bp, deg_cost_per_mwh=0.0)
    out.append(run("入市后 2025-11..2026-04", post, "A 新建集中式(不纳入机制)", bp0, ep, " 退化成本=0"))
    t = pd.concat(out, ignore_index=True)
    (root / "results").mkdir(exist_ok=True)
    t.to_csv(root / "results/baselines_gd.csv", index=False, encoding="utf-8-sig")
    show = t.copy()
    for c in ("spot_revenue", "cfd", "deg_cost", "net", "bess_gain"):
        show[c] = (show[c] / 1e4).round(0)
    for c in ("eq_cycles", "curtail_pct", "neg_export_pct", "pct_of_pf", "payback_yr"):
        show[c] = show[c].round(1)
    pd.set_option("display.width", 250)
    for (per, pl), grp in show.groupby(["period", "plant"], sort=False):
        print(f"\n[{per}] {pl}   （金额：万元/年）")
        print(grp.drop(columns=["period", "plant"]).to_string(index=False))

    # 负电价时的上网选择：只看价格 vs 看价格+溢价
    print("\n负电价时段的行为（无储能，入市后）：")
    for p in PLANTS:
        d = settlement.add_premium(post, **PLANTS[p])
        for mode in ("price_only", "economic"):
            sm = baselines.summarize(baselines.no_battery(d, bp, ep, sell_mode=mode), d, bp, 1.0)
            print(f"  {p:26s} {mode:10s} 弃光 {sm['curtail_pct']:.1f}%  负电价时上网 {sm['neg_export_pct']:.1f}%  "
                  f"年净收入 {sm['net'] / (len(d) / 8760) / 1e4:.0f} 万")
        print(f"  {'':26s} 月度溢价(元/MWh): {d.groupby(d.index.to_period('M')).premium.first().round(0).to_dict()}")


if __name__ == "__main__":
    main()
