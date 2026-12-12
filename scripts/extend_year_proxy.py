"""用公开日报（日均价）把储能增收从 2025-11~2026-04 外推到 2026-05~10。

只是量级估计：日报没有分时价格，无法重跑调度。做法是在有小时数据的 181 天上，
把每天的储能增收（毛利，未扣衰减）对日报里能拿到的三个量做回归，再套到后面 6 个月。
"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import exp

root = sys.argv[1] if len(sys.argv) > 1 else "."
daily = pd.read_csv(pathlib.Path(__file__).parents[1] / "data/collected/gd_daily_report_2025-11_2026-11.csv", parse_dates=["date"]).set_index("date")
daily["dip"] = daily.da_avg - daily.da_newenergy_avg          # 全电源均价 − 新能源均价：午间价格洼地的代理
daily["absdev"] = (daily.rt_avg - daily.da_avg).abs()

df, P, V, split, bp, ep = exp.prepare(root, plant="A")
lo = df.index.get_loc(pd.Timestamp("2025-11-01")); hi = len(df)
res = exp.eval_baselines(df, P, V, lo, hi, bp, ep)
base = res["无储能"]
gain = {}
for k in ("MPC", "MPC+预测", "完美预见"):
    r = res[k]
    g = (r["revenue"] + r["cfd_accrual"]) - (r["nb_net"] if k == "完美预见" else base["revenue"] + base["cfd_accrual"])   # 毛利口径，与 investment() 一致；完美预见对同信息的无储能电站
    gain[k] = g.resample("D").sum()
G = pd.DataFrame(gain)
X = daily.loc[G.index, ["rt_avg", "dip", "absdev"]]
ok = X.notna().all(axis=1)
out = []
fut = daily.loc["2026-05-01":"2026-10-31", ["rt_avg", "dip", "absdev"]].dropna()
for k in G:
    A = np.c_[np.ones(ok.sum()), X[ok].values]; y = G.loc[ok, k].values
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # 留一月交叉验证：看外推到没见过的月份误差多大
    errs = []
    for m in sorted(set(G.index.to_period("M"))):
        tr = ok & (G.index.to_period("M") != m); te = ok & (G.index.to_period("M") == m)
        b, *_ = np.linalg.lstsq(np.c_[np.ones(tr.sum()), X[tr].values], G.loc[tr, k].values, rcond=None)
        pred = (np.c_[np.ones(te.sum()), X[te].values] @ b).sum(); errs.append(pred / G.loc[te, k].sum() - 1)
    pred_fut = np.c_[np.ones(len(fut)), fut.values] @ beta
    obs = G[k].sum(); full = obs + pred_fut.sum()
    days = len(G) + len(fut)
    out.append(dict(策略=k, R2=round(r2, 2), 留一月误差范围=f"{min(errs):+.0%}~{max(errs):+.0%}",
                    实算181天_万元=round(obs / 1e4, 1), 外推184天_万元=round(pred_fut.sum() / 1e4, 1),
                    全年_万元=round(full / days * 365 / 1e4, 1), 仅前半年年化_万元=round(obs / len(G) * 365 / 1e4, 1)))
t = pd.DataFrame(out); print(t.to_string(index=False))
t.to_csv(pathlib.Path(__file__).parents[1] / "results/extend_year_proxy.csv", index=False, encoding="utf-8-sig")
print(daily.groupby(daily.index.to_period("M"))[["da_avg", "rt_avg", "da_newenergy_avg", "dip", "absdev"]].mean().round(1))
