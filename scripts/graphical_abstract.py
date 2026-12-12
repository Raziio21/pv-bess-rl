"""Graphical abstract for the CfD / co-located storage paper (Elsevier: 13 x 5 cm, readable at that size).

Values are taken from Table 3 of the AE manuscript (Table 2 of the Energy manuscript), Table S16 at Δ = β1 = 0.2, and Section 4.3.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.labelsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False})
DARK, MID, LIGHT, INK = "#1f4e8c", "#e08a2e", "#c3c8d0", "#222222"
CM = 1 / 2.54
W, H = 13.0, 5.0
fig = plt.figure(figsize=(W * CM, H * CM))

# ---- left: the rule inputs (figure coordinates) ----
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W); ax0.set_ylim(0, H); ax0.axis("off")


def box(x, y, w, h, lines, fc, ec):
    ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                 fc=fc, ec=ec, lw=0.8))
    n = len(lines)
    for i, (t, b) in enumerate(lines):
        ax0.text(x + w / 2, y + h * (n - i - 0.5) / n, t, ha="center", va="center", fontsize=8.5,
                 fontweight="bold" if b else "normal", color=INK)


box(0.10, 2.70, 3.55, 2.05, [("Proportional CfD", True), ("with a monthly", False), ("reference price", False)], "#dfe9f6", DARK)
box(0.10, 0.30, 3.55, 2.05, [("Discharge counted?", True), ("rules silent;", False), ("k = 0 is a stress test", False)], "#fbe6d0", MID)
ax0.add_patch(FancyArrowPatch((3.72, 2.52), (4.12, 2.52), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK))

# ---- middle: battery value by setting (Table 2/3 values, main sample) ----
ax1 = fig.add_axes([5.85 / W, 0.20, 2.95 / W, 0.76])
import pandas as pd, pathlib
RES = pathlib.Path(__file__).parents[1] / "results"
_f = pd.read_csv(RES / "factorial_ext.csv")
def _v(cfd, mode, k, strat):
    q = _f[(_f.cfd == cfd) & (_f["mode"] == mode) & (_f.strategy == strat)]
    if cfd == "on": q = q[(q.k == k) & ((q.ratio - 0.5).abs() < 1e-9)]
    return float(q.bess_value_wan.iloc[0]) / 100
v1, v3, v5, v2 = _v("off", "PT", None, "MPC"), _v("on", "PT", 1, "MPC"), _v("on", "PT", 0, "MPC"), _v("off", "TS", None, "日前计划（前一日价）")
_t = pd.read_csv(RES / "twostage.csv"); v7 = float(_t[(_t.beta1 - 0.2).abs() < 1e-9].E7_battery_value_two_stage.iloc[0])   # Δ = 0.2, β1 = 0.2
labels = ["No CfD", "CfD, k = 1", "CfD, k = 0", "DA plan", "Two-stage bid"]
vals = [v1, v3, v5, v2, v7]
cols = [LIGHT, DARK, MID, LIGHT, LIGHT]
pc = lambda a, b: "\u2212%d%%" % round(100 * (1 - a / b))
notes = ["", pc(v3, v1), "further " + pc(v5, v3), pc(v2, v1), pc(v7, v1)]
_s = pd.read_csv(RES / "investment_sensitivity.csv"); _s = _s[(_s.life == 15) & (_s.capex_kwh == 800) & (_s.rev_decay == 0)]
BE_LO, BE_HI = float(_s[_s.rate == 0.08].breakeven_capex_kwh.iloc[0]), float(_s[_s.rate == 0.04].breakeven_capex_kwh.iloc[0])
_k = pd.read_csv(RES / "k_decision.csv"); EVEN = float(_k[(_k.p_k1 - 0.5).abs() < 1e-9].breakeven_expected.iloc[0])
print("graphical abstract values", [round(x, 2) for x in vals], notes, round(BE_LO), round(BE_HI), round(EVEN))
y = list(range(len(vals)))[::-1]
ax1.barh(y, vals, color=cols, height=0.6, edgecolor=[INK if c == LIGHT else c for c in cols], linewidth=0.5)
for yi, v, n in zip(y, vals, notes):
    if n:
        ax1.text(v + 0.04, yi, n, va="center", ha="left", fontsize=8.5, color=INK, fontweight="bold")
ax1.set_yticks(y); ax1.set_yticklabels(labels)
ax1.set_xlim(0, 1.55); ax1.set_xticks([0, 0.5, 1.0, 1.5]); ax1.set_xticklabels(["0", "0.5", "1.0", "1.5"])
ax1.set_xlabel("Battery value, million CNY/yr", labelpad=1.5)
ax1.tick_params(length=2, pad=1.5)

# ---- right: break-even cost against 2026 costs ----
ax2 = fig.add_axes([10.45 / W, 0.20, 0.40 / W, 0.76])
ax2.add_patch(plt.Rectangle((0.1, BE_LO), 0.8, BE_HI - BE_LO, color=DARK))
ax2.plot([0.1, 0.9], [EVEN, EVEN], color=MID, lw=2.4, solid_capstyle="butt")
ax2.plot([0, 1], [600, 600], color="#555555", lw=0.9, ls="--")
ax2.plot([0, 1], [970, 970], color="#555555", lw=0.9, ls=":")
for yv, txt, c, b in [(970, "Turnkey", INK, False), (600, "Equipment", INK, False),
                      ((BE_LO + BE_HI) / 2, "Break-even", DARK, True), (EVEN, "Even odds", "#a65f12", True)]:
    ax2.text(1.3, yv, txt, va="center", ha="left", fontsize=8.5, color=c, fontweight="bold" if b else "normal")
ax2.set_xlim(0, 1); ax2.set_ylim(200, 1050); ax2.set_xticks([])
ax2.set_yticks([300, 600, 900])
ax2.set_ylabel("CNY/kWh", labelpad=1.5)
ax2.spines["bottom"].set_visible(False)
ax2.tick_params(length=2, pad=1.5)

for ext, kw in [("png", {"dpi": 600}), ("pdf", {}), ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
    fig.savefig(f"results/figs/graphical_abstract.{ext}", **kw)
print("saved")
