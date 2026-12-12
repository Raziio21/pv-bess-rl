"""用实测 15 分钟光伏出力检验"小时模型低估偏差考核"的幅度（论文 6.3 节）。

数据：Chen & Xu (2022), Scientific Data 9:577, doi:10.1038/s41597-022-01696-6，国家电网新能源预测大赛
8 座光伏电站（30–130 MW），2019–2020，15 分钟。下载：
    git clone --depth 1 https://github.com/Bob05757/Renewable-energy-generation-input-feature-variables-analysis.git data/raw/sgcc
方法：
  1. 每座电站把 15 分钟出力减去所在小时均值，得到"小时内残差"（按装机归一），按该小时容量系数分 10 档汇总。
  2. 对本文主样本电站 A（两部制、日前计划）的每个小时，从同档残差中随机抽一组，叠加到小时上网电量上，
     得到 15 分钟出力（小时电量不变）；日前出清曲线 ① 小时内取平、② 小时内线性插值（更接近 96 点申报）。
  3. 按结算细则 9.2.2.6 分别在 15 分钟和小时分辨率计算考核基数 F，报告比值。
输出 results/real15.csv（各电站小时内波动统计）、results/real15_agg.csv（F 比值）。
用法：python scripts/real15.py 数据根目录 [sgcc 仓库路径]
"""
import sys, pathlib, glob, re
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "src"))
ROOT = sys.argv[1]
SG = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(ROOT) / "data/raw/sgcc"
OUT = HERE.parents[0] / "results"
import exp
from pvbess import twosettle

# ---- 1. 实测小时内残差 ----
stats, pools = [], {b: [] for b in range(10)}
for f in sorted(glob.glob(str(SG / "data_processed/solar_stations/*.xlsx"))):
    cap = float(re.search(r"capacity-(\d+)MW", f).group(1))
    d = pd.read_excel(f, usecols=lambda c: c.startswith("Time") or c.startswith("Power")); d.columns = ["t", "p"]
    d["t"] = pd.to_datetime(d.t); d = d.set_index("t")
    d["p"] = d.p.clip(lower=0) / cap
    h = d.p.resample("h").transform("mean")
    d["r"] = d.p - h
    g = d.groupby(d.index.floor("h"))
    m = g.p.mean(); n = g.p.count()
    R = d.r.to_numpy()[: len(d) // 4 * 4].reshape(-1, 4)
    M = m.to_numpy()[: len(R)]
    keep = (M > 0.02) & ~np.isnan(R).any(axis=1) & ~np.isnan(M)
    for b in range(10):
        sel = keep & (np.minimum((M * 10).astype(int), 9) == b)
        pools[b].append(R[sel])
    dayr = R[keep]
    stats.append(dict(station=pathlib.Path(f).stem, cap_mw=cap, day_hours=int(keep.sum()),
                      intra_hour_sd_pct_cap=100 * dayr.std(), intra_hour_sd_pct_output=100 * (np.abs(dayr).mean() / M[keep].mean()),
                      p95_abs_pct_cap=100 * np.percentile(np.abs(dayr), 95)))
pools = {b: np.vstack(v) if v else np.zeros((1, 4)) for b, v in pools.items()}
st = pd.DataFrame(stats); st.to_csv(OUT / "real15.csv", index=False, encoding="utf-8-sig")
print(st.round(2).to_string(index=False))

# ---- 2–3. 叠加到主样本，比较 F ----
df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source="ext")
d = df.loc["2026-01-01":"2026-09-16"]
cap = ep.grid_limit_mw
r = twosettle.run(d, bp, ep, "naive")
q, qd, pda = r.export_mw.to_numpy(), r.q_da.to_numpy(), np.abs(d.price_da.to_numpy())


def F(qq, qqd, p, h, delta):
    ref = np.maximum(qq, 0); den = np.where(ref >= 0.2 * cap, ref, 0.2 * cap)
    return (ref * np.maximum(np.abs(qq - qqd) / den - delta, 0) * h * p).sum()


# 日前曲线小时内线性插值（以小时中点为节点）
tq = np.arange(len(qd)) + 0.5; t4 = (np.arange(len(qd) * 4) + 0.5) / 4
qd_lin = np.interp(t4, tq, qd)
rng = np.random.default_rng(0)
rows = []
for delta in (0.1, 0.2, 0.3):
    Fh = F(q, qd, pda, 1.0, delta)
    for plan, qd4 in (("flat", np.repeat(qd, 4)), ("linear", qd_lin)):
        vals = []
        for rep in range(20):
            b = np.minimum((q / cap * 10).astype(int), 9)
            res = np.zeros((len(q), 4))
            for k in range(10):
                idx = np.flatnonzero((b == k) & (q > 0.02 * cap))
                if len(idx):
                    res[idx] = pools[k][rng.integers(0, len(pools[k]), len(idx))]
            q4 = np.clip(q[:, None] + cap * res, 0, cap).ravel()
            vals.append(F(q4, qd4, np.repeat(pda, 4), 0.25, delta) / Fh)
        rows.append(dict(delta=delta, plan_within_hour=plan, F15_over_Fhour=float(np.mean(vals)), sd=float(np.std(vals))))
a = pd.DataFrame(rows); a.to_csv(OUT / "real15_agg.csv", index=False, encoding="utf-8-sig")
print(a.round(3).to_string(index=False))
