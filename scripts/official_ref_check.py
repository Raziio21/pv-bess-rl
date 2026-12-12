"""把官方月度光伏参考价代入，重算 B、C 两类电站（2025-11~2026-04），与模型估计参考价的结果对比。"""
import sys, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp
from pvbess.settlement import monthly_ref_price
root = sys.argv[1]
rows = []
for plant in "BC":
    for off in (False, True):
        df, P, V, split, bp, ep = exp.prepare(root, plant=plant, official_ref=off)
        lo = df.index.get_loc(pd.Timestamp("2025-11-01")); hi = len(df); days = (hi - lo) / 24
        res = exp.eval_baselines(df, P, V, lo, hi, bp, ep)
        tot = lambda r: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum()
        b = res["无储能"]
        row = dict(电站=plant, 参考价="官方" if off else "模型估计",
                   无储能收入_万元年=round(tot(b) / days * 365 / 1e4),
                   其中差价收入=round(b["cfd_accrual"].sum() / days * 365 / 1e4),
                   无储能弃电率=round(b["curtail_mw"].sum() / df["pv_mw"].iloc[lo:hi].sum() * 100, 2))
        for k in ("MPC", "MPC+预测", "完美预见"):
            row[k + "_增收"] = round(((tot(res[k]) - res[k]["nb_net"].sum()) if k == "完美预见" else (tot(res[k]) - tot(b))) / days * 365 / 1e4)
        rows.append(row)
t = pd.DataFrame(rows); print(t.to_string(index=False))
t.to_csv(pathlib.Path(__file__).parents[1] / "results/official_ref_check.csv", index=False, encoding="utf-8-sig")
df, *_ = exp.prepare(root, plant="B")
m = monthly_ref_price(df).loc["2025-11":]
o = pd.read_csv(pathlib.Path(__file__).parents[1] / "data/collected/gd_official_ref_price.csv", index_col=0)["pv"]
o.index = pd.PeriodIndex(o.index, freq="M")
c = pd.DataFrame({"模型": m.round(1), "官方": o.reindex(m.index)}); c["偏差%"] = ((c.模型 / c.官方 - 1) * 100).round(0)
c["实时均价"] = df["price"].groupby(df.index.to_period("M")).mean().reindex(m.index).round(1); c["官方/实时"] = (c.官方 / c.实时均价).round(2)
print(c)
