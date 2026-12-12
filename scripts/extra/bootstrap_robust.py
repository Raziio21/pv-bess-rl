"""Robustness of the bootstrap intervals (added 2 Dec 2026): 90% and 95% intervals, block lengths of 7, 14 and 28 days,
and a month-stratified version that resamples 7-day blocks within each calendar month, so every draw keeps the
seasonal mix and the monthly premium structure of the sample. All versions resample realised daily battery gains of
fixed simulated schedules; dispatch is not re-run. Writes results/bootstrap_robust.csv.
Usage: python bootstrap_robust.py DAILY_DIR [n_boot]"""
import sys, pathlib, numpy as np, pandas as pd
D = pathlib.Path(sys.argv[1]); NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
def gain(f, s):
    x = pd.read_pickle(D / f); return x[s] - x["无储能"]
G = pd.DataFrame({"V1": gain("off_PT_k1_r0.0.pkl", "MPC"), "V2": gain("off_TS_k1_r0.0.pkl", "日前计划（前一日价）"),
                  "V3": gain("on_PT_k1_r0.5.pkl", "MPC"), "V4": gain("on_TS_k1_r0.5.pkl", "日前计划（前一日价）"),
                  "V5": gain("on_PT_k0_r0.5.pkl", "MPC"), "V6": gain("on_TS_k0_r0.5.pkl", "日前计划（前一日价）")})
NAMES = ["CfD, k = 1, price-taker", "CfD, k = 1, two-settlement", "Excluding discharge, price-taker",
         "Excluding discharge, two-settlement", "Day-ahead scheduling, no CfD", "Interaction, k = 1, million CNY/yr"]
SCALE = 365 / len(G) / 1e6
def eff(S):
    return np.array([(S[2] / S[0] - 1) * 100, (S[3] / S[1] - 1) * 100, (S[4] / S[2] - 1) * 100, (S[5] / S[3] - 1) * 100,
                     (S[1] / S[0] - 1) * 100, (S[3] - S[1] - S[2] + S[0]) * SCALE])
X = G.to_numpy(); point = eff(X.sum(0)); rng = np.random.default_rng(0)
def plain(L):
    b = np.arange(len(X)) // L; sums = np.array([X[b == j].sum(0) for j in np.unique(b)])
    return np.array([eff(sums[rng.integers(0, len(sums), len(sums))].sum(0)) for _ in range(NB)])
def stratified(L=7):
    mon = G.index.to_period("M"); groups = []
    for m in mon.unique():
        Xm = X[mon == m]; b = np.arange(len(Xm)) // L
        groups.append(np.array([Xm[b == j].sum(0) for j in np.unique(b)]))
    return np.array([eff(sum(g[rng.integers(0, len(g), len(g))].sum(0) for g in groups)) for _ in range(NB)])
rows = []
for lab, B in (("7-day blocks", plain(7)), ("14-day blocks", plain(14)), ("28-day blocks", plain(28)), ("7-day blocks within months", stratified(7))):
    for j, nm in enumerate(NAMES):
        q = np.percentile(B[:, j], [2.5, 5, 95, 97.5])
        rows.append(dict(method=lab, effect=nm, point=point[j], ci90_lo=q[1], ci90_hi=q[2], ci95_lo=q[0], ci95_hi=q[3],
                         share_below_minus100=float((B[:, j] < -100).mean()) if j < 5 else float("nan")))
import os
T = pd.DataFrame(rows); T.to_csv(os.environ.get("BOOT_OUT", pathlib.Path(__file__).parents[2] / "results/bootstrap_robust.csv"), index=False)
print(T.round(1).to_string(index=False))
