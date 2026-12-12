"""Table 4 effects with 90% CIs by a weekly block bootstrap, and month-by-month sign stability.
Usage: python bootstrap_effects.py DAILY_DIR [n_boot]   (DAILY_DIR from factorial.py with PVBESS_DAILY set)"""
import sys, pathlib, numpy as np, pandas as pd
D = pathlib.Path(sys.argv[1]); NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
def gain(f, strat):
    x = pd.read_pickle(D / f); return x[strat] - x["无储能"]
G = pd.DataFrame({
    "V1": gain("off_PT_k1_r0.0.pkl", "MPC"), "V2": gain("off_TS_k1_r0.0.pkl", "日前计划（前一日价）"),
    "V3": gain("on_PT_k1_r0.5.pkl", "MPC"), "V4": gain("on_TS_k1_r0.5.pkl", "日前计划（前一日价）"),
    "V5": gain("on_PT_k0_r0.5.pkl", "MPC"), "V6": gain("on_TS_k0_r0.5.pkl", "日前计划（前一日价）")})
def effects(S):   # S: summed gains (any scale)
    return pd.Series({"CfD effect, PT, k=1 (%)": 100 * (S.V3 / S.V1 - 1), "CfD effect, TS, k=1 (%)": 100 * (S.V4 / S.V2 - 1),
                      "Excluding discharge, PT (% of k=1 value)": 100 * (S.V5 / S.V3 - 1),
                      "Excluding discharge, TS (% of k=1 value)": 100 * (S.V6 / S.V4 - 1),
                      "Day-ahead scheduling, no CfD (%)": 100 * (S.V2 / S.V1 - 1),
                      "Interaction, k=1 (million CNY/yr)": (S.V4 - S.V2 - S.V3 + S.V1) / 1e6 * 365 / len(G)})
point = effects(G.sum())
wk = (np.arange(len(G)) // 7); blocks = [G[wk == b] for b in np.unique(wk)]
rng = np.random.default_rng(0); sums = np.array([b.sum().to_numpy() for b in blocks]); lens = np.array([len(b) for b in blocks])
bs = []
for _ in range(NB):
    i = rng.integers(0, len(blocks), len(blocks))
    S = pd.Series(sums[i].sum(0), index=G.columns)
    e = effects(S); e["Interaction, k=1 (million CNY/yr)"] = (S.V4 - S.V2 - S.V3 + S.V1) / 1e6 * 365 / lens[i].sum(); bs.append(e)
B = pd.DataFrame(bs)
M = G.groupby(G.index.to_period("M")).sum().apply(effects, axis=1)
out = pd.DataFrame({"point": point, "ci05": B.quantile(0.05), "ci95": B.quantile(0.95),
                    "months_same_sign": [(np.sign(M[c]) == np.sign(point[c])).sum() for c in point.index],
                    "months": len(M), "month_min": M.min(), "month_max": M.max()})
print(out.round(1).to_string())
out.to_csv(pathlib.Path(__file__).parents[2] / "results" / "bootstrap_effects.csv", encoding="utf-8-sig")
print(M.round(1).to_string())
