"""敏感性：取消"出力受限时段初期不纳入考核"的豁免（南方区域"两个细则"2026 修订征求意见稿的方向）。

对 A、B 两部制电站，比较豁免/不豁免时的考核基数 F 和实时重调度的 β1 临界值
（临界值 = 重调度多赚的钱 ÷ 重调度多出的考核基数）。主样本与对照样本各算一次。
输出 results/curtail_exempt.csv。用法：python scripts/curtail_exempt.py 数据根目录
"""
import sys, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp
from pvbess import twosettle

root = sys.argv[1]
SAMPLES = {"main": ("ext", "2026-01-01", "2026-09-17", "MPC"),
           "comparison": (None, "2025-11-01", None, "MPC+预测")}
rows = []
for sname, (src, LO, HI, rd) in SAMPLES.items():
    for plant in "AB":
        kw = dict(price_source=src) if src else {}
        df, P, V, split, bp, ep = exp.prepare(root, plant=plant, **kw)
        lo = df.index.get_loc(pd.Timestamp(LO)); hi = df.index.get_loc(pd.Timestamp(HI)) if HI else len(df)
        d = df.iloc[lo:hi]; yrs = len(d) / 8760
        rt = exp.eval_baselines(df, P, V, lo, hi, bp, ep)
        runs = {"none": twosettle.run(d, bp, ep, "naive", with_battery=False),
                "da": twosettle.run(d, bp, ep, "naive"),
                "rd": twosettle.run(d, bp, ep, "naive", rt_actions=rt[rd]["p_bat_mw"].to_numpy())}
        net = {k: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum() / yrs for k, r in runs.items()}
        for delta in (0.1, 0.2, 0.3):
            for ex in (True, False):
                F = {k: twosettle.deviation_costs(r, d, ep.grid_limit_mw, delta, exempt_curtailed=ex)["penalty_per_beta"] / yrs
                     for k, r in runs.items()}
                rows.append(dict(sample=sname, plant=plant, delta=delta, exempt=ex,
                                 F_none_wan=F["none"] / 1e4, F_da_wan=F["da"] / 1e4, F_rd_wan=F["rd"] / 1e4,
                                 rd_extra_gain_wan=(net["rd"] - net["da"]) / 1e4,
                                 beta1_threshold=(net["rd"] - net["da"]) / max(F["rd"] - F["da"], 1e-9)))
out = pd.DataFrame(rows)
out.to_csv(pathlib.Path(__file__).parents[1] / "results" / "curtail_exempt.csv", index=False, encoding="utf-8-sig")
print(out.round(3).to_string())
