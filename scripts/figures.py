"""论文图：制度作用分解、机制电量比例—储能价值、盈亏平衡边界。输出 results/figs/*.png。"""
import pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = pathlib.Path(__file__).parents[1] / "results"; F = R / "figs"
f = pd.read_csv(R / "factorial_ext.csv")
ETA, E, RNG, DEG = 0.9025, 40.0, 0.8, 60.0
f["gross_wan"] = f.bess_value_wan + DEG * f.eq_cycles * 2 * E * RNG / 1e4
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#2b6cb0", "#c05621", "#718096"

# 图 1：制度作用分解（可实施策略：PT 用 MPC，TS 用日前计划）
def val(cfd, mode, k, strat):
    g = f[(f.cfd == cfd) & (f["mode"] == mode) & (f.strategy == strat) & (f.ratio.isin([0.0, 0.5]))]
    if cfd == "on":
        g = g[g.k == k]
    return float(g.bess_value_wan.iloc[0])
cells = [("No CfD\nprice-taker", "off", "PT", 1, "MPC"), ("No CfD\ntwo-settle", "off", "TS", 1, "日前计划（前一日价）"),
         ("CfD, k=1\nprice-taker", "on", "PT", 1, "MPC"), ("CfD, k=1\ntwo-settle", "on", "TS", 1, "日前计划（前一日价）"),
         ("CfD, k=0\nprice-taker", "on", "PT", 0, "MPC"), ("CfD, k=0\ntwo-settle", "on", "TS", 0, "日前计划（前一日价）")]
v = [val(c, m, k, s) for _, c, m, k, s in cells]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.bar(range(6), v, color=[C3, C3, C1, C1, C2, C2])
for i, x in enumerate(v):
    ax.text(i, x + 2, f"{x:.0f}", ha="center")
ax.set_xticks(range(6), [c[0] for c in cells]); ax.set_ylabel("Battery value (10k CNY/yr)")
ax.set_title("Battery value under six institutional settings (plant A profile, Jan–Sep 2026)")
fig.tight_layout(); fig.savefig(F / "fig_factorial.png", dpi=200); plt.close(fig)

# 图 2：机制电量比例（溢价）—储能价值，含理论楔子线
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for k, col in ((1, C1), (0, C2)):
    g = pd.concat([f[(f.cfd == "off") & (f["mode"] == "PT")], f[(f.cfd == "on") & (f["mode"] == "PT") & (f.k == k)]])
    for strat, ls in (("MPC", "-"), ("完美预见", "--")):
        h = g[g.strategy == strat].sort_values("mean_premium")
        ax.plot(h.mean_premium, h.bess_value_wan, ls, marker="o", color=col, label=f"k={k}, {'MPC' if strat == 'MPC' else 'perfect foresight'}")
    h = g[g.strategy == "MPC"].sort_values("mean_premium")
    v0, c0 = h.bess_value_wan.iloc[0], h.pv_charged_mwh_yr.iloc[0]
    pi = np.linspace(0, 210, 50)
    ax.plot(pi, v0 - (1 - ETA * k) * pi * c0 / 1e4, ":", color=col, lw=1)
ax.axvline(50, color="grey", lw=0.6); ax.text(52, 5, "premium > |price floor|:\nno curtailment", fontsize=7, color="grey")
ax.set_xlabel("CfD premium π = ratio × (strike − reference price), CNY/MWh")
ax.set_ylabel("Battery value (10k CNY/yr)"); ax.legend(fontsize=7, frameon=False); ax.set_ylim(bottom=-5)
fig.tight_layout(); fig.savefig(F / "fig_premium_curve.png", dpi=200); plt.close(fig)

# 图 3：盈亏平衡造价边界（毛增益，15 年，6%，运维 1.5%）
ann = sum(1.06 ** -t for t in range(1, 16))
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for k, col in ((1, C1), (0, C2)):
    g = pd.concat([f[(f.cfd == "off") & (f["mode"] == "PT")], f[(f.cfd == "on") & (f["mode"] == "PT") & (f.k == k)]])
    for strat, ls in (("MPC", "-"), ("完美预见", "--")):
        h = g[g.strategy == strat].sort_values("mean_premium")
        be = h.gross_wan * 1e4 * ann / (1 + 0.015 * ann) / 40_000
        ax.plot(h.mean_premium, be, ls, marker="o", color=col, label=f"k={k}, {'MPC' if strat == 'MPC' else 'perfect foresight'}")
for y, lab in ((800, "800 CNY/kWh (base)"), (600, "600")):
    ax.axhline(y, color="grey", lw=0.6, ls=":"); ax.text(2, y + 10, lab, fontsize=7, color="grey")
ax.set_xlabel("CfD premium π, CNY/MWh"); ax.set_ylabel("Break-even capital cost (CNY/kWh)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(F / "fig_breakeven.png", dpi=200); plt.close(fig)
# 图 3、图 4：主样本按策略的储能净收益与盈亏平衡造价（extended_results / investment_extended）
LAB = {"MPC": "MPC", "完美预见": "Perfect foresight", "日前计划（前一日价）": "DA plan, D−1 price",
       "日前计划（前一日+前一周均价）": "DA plan, D−1/D−7 average", "日前计划（日前价完美预见）": "DA plan, perfect DA price",
       "日前计划 + 实时按 MPC 重调度": "DA plan + RT re-dispatch"}
MODE = {"实时单一价": "price-taker", "两部制": "two-settlement"}
def colr(s):
    return C3 if s == "Perfect foresight" else (C2 if s.startswith("DA") else C1)
def hbar(rows, fname, xlabel, xmax, fmt, ref=None):
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(rows) + 1.2)); y = 0; yt = []; yl = []; prev = None
    for g, s, v, note in rows:
        if prev is not None and g != prev:
            y += 0.6
        prev = g
        ax.barh(y, v, color=colr(s), height=0.75); ax.text(v + xmax * 0.01, y, fmt(v, note), va="center", fontsize=7.5)
        yt.append(y); yl.append(f"{g} · {s}"); y += 1
    if ref:
        ax.axvline(ref, color="k", lw=0.8, ls=":"); ax.text(ref - xmax * 0.01, -0.9, f"assumed capex {ref}", fontsize=7.5, ha="right")
    ax.set_yticks(yt, yl, fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, xmax); ax.set_xlabel(xlabel)
    fig.tight_layout(); fig.savefig(F / fname, dpi=200); plt.close(fig)
e = pd.read_csv(R / "extended_results.csv"); e = e[e.strategy != "无储能"]
hbar([(f"{r.plant}, {MODE[r['mode']]}", LAB[r.strategy], r.bess_gain / 1e6, r.pct_of_rt_pf) for _, r in e.iterrows()],
     "fig_strategy_main.png", "Net storage gain, million CNY/yr (% of RT perfect-foresight value)", 3.9,
     lambda v, n: f"{v:.2f}  ({n:.0f}%)")
i = pd.read_csv(R / "investment_extended.csv")
SC = {"A 实时单一价": "A, price-taker", "B 实时单一价": "B, price-taker", "C 实时单一价": "C, price-taker",
      "A 两部制": "A, two-settlement", "B 两部制": "B, two-settlement"}
i["o"] = i.scenario.map(list(SC).index); i = i.sort_values("o", kind="stable")
hbar([(SC[r.scenario], LAB[r.strategy], r.breakeven_capex_kwh, None) for _, r in i.iterrows()],
     "fig_breakeven_strategy_main.png", "Break-even battery capital cost, CNY/kWh (15-yr life, 6%, O&M 1.5%/yr)", 1100,
     lambda v, n: f"{v:.0f}", ref=800)
print("ok")
