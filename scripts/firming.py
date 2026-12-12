"""储能用于补偿光伏预测误差（"跟踪日前出清曲线"）与功率预测偏差考核的权衡。

对 A、B：日前计划（前一日价）+ 实时按 firm 比例补偿预测误差，firm ∈ {0, 0.5, 1}。
输出每单位 β1 的考核成本、偏差收益回收与储能增益；并给出使"补偿"优于"不补偿"的 β1 门槛。
用法：python scripts/firming.py 数据根目录 [base|ext]
"""
import sys, pathlib
import numpy as np, pandas as pd
root = sys.argv[1]; sample = sys.argv[2] if len(sys.argv) > 2 else "base"
sys.argv = [sys.argv[0], root]
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp
from pvbess import twosettle
LO, HI, src = ("2025-11-01", "2026-05-01", "usp") if sample == "base" else ("2026-01-01", "2026-09-17", "ext")
rows = []
for plant in "AB":
    kw = dict(plant=plant) if src == "usp" else dict(plant=plant, price_source="ext")
    df, P, V, split, bp, ep = exp.prepare(root, **kw)
    d = df.loc[LO:HI].iloc[:-1] if src == "ext" else df.loc[LO:]
    d = d.loc[:pd.Timestamp(HI) - pd.Timedelta(hours=1)]
    yrs = len(d) / 8760
    nb = twosettle.run(d, bp, ep, "naive", with_battery=False)
    base_net = (nb["revenue"] + nb["cfd_accrual"] - nb["deg_cost"]).sum()
    for firm in (0.0, 0.5, 1.0):
        r = twosettle.run(d, bp, ep, "naive", firm=firm)
        net = (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum()
        for delta in (0.1, 0.2, 0.3):
            c = twosettle.deviation_costs(r, d, ep.grid_limit_mw, delta)
            c0 = twosettle.deviation_costs(nb, d, ep.grid_limit_mw, delta)
            rows.append(dict(sample=sample, plant=plant, firm=firm, delta=delta,
                             bess_gain_wan=(net - base_net) / yrs / 1e4,
                             pen_per_beta_wan=c["penalty_per_beta"] / yrs / 1e4,
                             pen_per_beta_nobatt_wan=c0["penalty_per_beta"] / yrs / 1e4,
                             clawback_wan=c["clawback"] / yrs / 1e4, clawback_nobatt_wan=c0["clawback"] / yrs / 1e4))
t = pd.DataFrame(rows)
# 储能"含考核"价值 = 储能增益 − β1·(考核/β 差) − 回收差
for b in (0.0, 0.1, 0.2, 0.5, 1.0):
    t[f"value_beta{b}"] = t.bess_gain_wan - b * (t.pen_per_beta_wan - t.pen_per_beta_nobatt_wan) - (t.clawback_wan - t.clawback_nobatt_wan)
out = pathlib.Path(__file__).parents[1] / "results" / f"firming_{sample}.csv"
t.to_csv(out, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(t.round(1).to_string(index=False))
