"""Journal figures for the Applied Energy manuscript.

All figures are drawn at the printed width of 14.5 cm and saved at 300 dpi, with no
text smaller than 8.5 pt at that size and no titles inside the figures. Colours differ
in lightness as well as hue, so the figures remain readable in greyscale.
Output: Fig. 1 (schematic) and Figs. 2-5 in the review folder.
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

R = pathlib.Path(__file__).parents[1] / "results"
OUT = pathlib.Path("results/figs")
CM = 1 / 2.54
W = 14.5 * CM
DPI = 300
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": DPI, "figure.dpi": 100,
})
DARK, MID, LIGHT, INK = "#1f4e8c", "#e08a2e", "#c3c8d0", "#222222"

f = pd.read_csv(R / "factorial_ext.csv")
ETA, E, RNG, DEG = 0.9025, 40.0, 0.8, 60.0
f["gross_wan"] = f.bess_value_wan + DEG * f.eq_cycles * 2 * E * RNG / 1e4


def curve_data(k):
    return pd.concat([f[(f.cfd == "off") & (f["mode"] == "PT")],
                      f[(f.cfd == "on") & (f["mode"] == "PT") & (f.k == k)]])


# ---------------------------------------------------------------- Fig. 1
def box(ax, x, y, w, h, text, face, edge, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=face, ec=edge, lw=0.9))
    lines = text.split("\n")
    n = len(lines)
    lh = 0.052
    y0 = y + h / 2 + (n - 1) * lh / 2
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y0 - i * lh, line, ha="center", va="center", fontsize=8.5,
                fontweight="bold" if (bold_first and i == 0) else "normal", color=INK)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#555555",
                                 shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(W, 8.2 * CM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
top_y, top_h = 0.80, 0.16
mid_y, mid_h = 0.36, 0.30
bot_y, bot_h = 0.03, 0.15
grey_f, grey_e = "#eeeeea", "#6b6b63"
blue_f, blue_e = "#dfe9f6", DARK
tw = 0.30; tx = [0.015, 0.35, 0.685]
box(ax, tx[0], top_y, tw, top_h, "Proportional CfD\nmonthly reference price $R_m$", grey_f, grey_e)
box(ax, tx[1], top_y, tw, top_h, "Metering of discharge\nk = 1 counts, k = 0 excluded", grey_f, grey_e)
box(ax, tx[2], top_y, tw, top_h, "Two-settlement\nDA schedule, RT deviations", grey_f, grey_e)
mw = 0.226; mx = [0.010, 0.259, 0.508, 0.757]
box(ax, mx[0], mid_y, mw, mid_h, "Premium constant\nwithin the month,\nintraday spread\nunchanged (Prop. 4)", blue_f, blue_e)
box(ax, mx[1], mid_y, mw, mid_h, "Throughput charge\n$w=(1-\\eta k)\\pi$\nper stored MWh\n(Props. 1–2)", blue_f, blue_e)
box(ax, mx[2], mid_y, mw, mid_h, "Curtailment term:\nno free PV once π\nexceeds 50 CNY/MWh\n(Prop. 3)", blue_f, blue_e)
box(ax, mx[3], mid_y, mw, mid_h, "Schedule fixed\nbefore DA prices,\nre-dispatch\ncharged $\\beta_1 F$", blue_f, blue_e)
box(ax, 0.17, bot_y, 0.66, bot_h, "Battery value and break-even cost\n$V(0)-\\int_0^w C\\,ds$ − curtailment term − two-settlement loss",
    grey_f, grey_e)
c = lambda i, w, x: x[i] + w / 2
for j in (0, 1, 2):
    arrow(ax, (c(0, tw, tx), top_y), (c(j, mw, mx), mid_y + mid_h))
arrow(ax, (c(1, tw, tx), top_y), (c(1, mw, mx) + 0.03, mid_y + mid_h))
arrow(ax, (c(2, tw, tx), top_y), (c(3, mw, mx), mid_y + mid_h))
for j in range(4):
    arrow(ax, (c(j, mw, mx), mid_y), (0.5 + (j - 1.5) * 0.06, bot_y + bot_h))
fig.savefig(OUT / "f1_journal.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 2
fig, ax = plt.subplots(figsize=(W, 8.6 * CM))
STY = {1: (DARK, "o"), 0: (MID, "s")}
for k in (1, 0):
    col, mk = STY[k]
    g = curve_data(k)
    for strat, ls, lab in (("MPC", "-", "MPC"), ("完美预见", "--", "perfect foresight")):
        h = g[g.strategy == strat].sort_values("mean_premium")
        ax.plot(h.mean_premium, h.bess_value_wan / 100, ls, marker=mk, ms=4.5, color=col, lw=1.4,
                label=f"k = {k}, {lab}")
    h = g[g.strategy == "MPC"].sort_values("mean_premium")
    v0, c0 = h.bess_value_wan.iloc[0], h.pv_charged_mwh_yr.iloc[0]
    pi = np.linspace(0, 210, 50)
    ax.plot(pi, (v0 - (1 - ETA * k) * pi * c0 / 1e4) / 100, ":", color=col, lw=1.1,
            label=f"k = {k}, first-order wedge")
ax.axvline(50, color="#777777", lw=0.8, ls="-.", label="π = |price floor|, 50 CNY/MWh")
ax.set_xlabel("CfD premium π = ratio × (mechanism price − reference price), CNY/MWh")
ax.set_ylabel("Battery value, million CNY/yr")
ax.set_ylim(-0.05, 3.5); ax.set_xlim(-5, 215)
H = [Line2D([], [], color=DARK, marker="o", ms=4.5, lw=1.4, label="k = 1, discharge counts"),
     Line2D([], [], color=MID, marker="s", ms=4.5, lw=1.4, label="k = 0, discharge excluded"),
     Line2D([], [], color="#777777", lw=0.8, ls="-.", label="π = |price floor|"),
     Line2D([], [], color=INK, lw=1.4, ls="-", label="MPC"),
     Line2D([], [], color=INK, lw=1.4, ls="--", label="Perfect foresight"),
     Line2D([], [], color=INK, lw=1.1, ls=":", label="First-order wedge")]
fig.legend(handles=H, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.4,
           handlelength=2.6)
fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(OUT / "f2.png", dpi=DPI); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3
ann = sum(1.06 ** -t for t in range(1, 16))
fig, ax = plt.subplots(figsize=(W, 8.6 * CM))
for k in (1, 0):
    col, mk = STY[k]
    g = curve_data(k)
    for strat, ls, lab in (("MPC", "-", "MPC"), ("完美预见", "--", "perfect foresight")):
        h = g[g.strategy == strat].sort_values("mean_premium")
        be = h.gross_wan * 1e4 * ann / (1 + 0.015 * ann) / 40_000
        ax.plot(h.mean_premium, be, ls, marker=mk, ms=4.5, color=col, lw=1.4, label=f"k = {k}, {lab}")
ax.axhline(800, color=INK, lw=0.9, ls=":", label="Assumed capital cost, 800 CNY/kWh")
ax.axhline(600, color="#777777", lw=0.9, ls="-.", label="2026 equipment price, about 600 CNY/kWh")
ax.set_xlabel("CfD premium π, CNY/MWh"); ax.set_ylabel("Break-even capital cost, CNY/kWh")
ax.set_ylim(0, 1100); ax.set_xlim(-5, 215)
H = [Line2D([], [], color=DARK, marker="o", ms=4.5, lw=1.4, label="k = 1, discharge counts"),
     Line2D([], [], color=MID, marker="s", ms=4.5, lw=1.4, label="k = 0, discharge excluded"),
     Line2D([], [], color=INK, lw=0.9, ls=":", label="Assumed cost, 800"),
     Line2D([], [], color=INK, lw=1.4, ls="-", label="MPC"),
     Line2D([], [], color=INK, lw=1.4, ls="--", label="Perfect foresight"),
     Line2D([], [], color="#777777", lw=0.9, ls="-.", label="2026 equipment, ≈600")]
fig.legend(handles=H, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
           handlelength=2.2)
fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(OUT / "f3.png", dpi=DPI); plt.close(fig)

# ---------------------------------------------------------------- Figs. 4 and 5
LAB = {"MPC": "MPC", "完美预见": "Perfect foresight", "日前计划（前一日价）": "DA plan, D−1 price",
       "日前计划（前一日+前一周均价）": "DA plan, D−1/D−7 average", "日前计划（日前价完美预见）": "DA plan, perfect DA price",
       "日前计划 + 实时按 MPC 重调度": "DA plan + RT re-dispatch"}
MODE = {"实时单一价": "price-taker", "两部制": "two-settlement"}


def colr(s):
    return LIGHT if s == "Perfect foresight" else (MID if s.startswith("DA") else DARK)


def hbar(rows, fname, xlabel, xmax, fmt, ref=None):
    fig, ax = plt.subplots(figsize=(W, (0.62 * len(rows) + 2.6) * CM))
    y = 0; yt = []; yl = []; prev = None
    for g, s, v, note in rows:
        if prev is not None and g != prev:
            y += 0.6
        prev = g
        ax.barh(y, v, color=colr(s), height=0.75, edgecolor="#555555" if s == "Perfect foresight" else "none",
                lw=0.5)
        ax.text(v + xmax * 0.012, y, fmt(v, note), va="center", fontsize=8.5, color=INK)
        yt.append(y); yl.append(f"{g} · {s}"); y += 1
    if ref:
        ax.axvline(ref, color=INK, lw=0.9, ls=":", label=f"Assumed capital cost, {ref} CNY/kWh")
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    ax.set_yticks(yt, yl); ax.invert_yaxis(); ax.set_xlim(0, xmax); ax.set_xlabel(xlabel)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=DPI); plt.close(fig)


e = pd.read_csv(R / "extended_results.csv"); e = e[e.strategy != "无储能"]
hbar([(f"{r.plant}, {MODE[r['mode']]}", LAB[r.strategy], r.bess_gain / 1e6, r.pct_of_rt_pf) for _, r in e.iterrows()],
     "f4.png", "Net storage gain, million CNY/yr\n(in brackets: share of RT perfect-foresight value)", 4.2,
     lambda v, n: f"{v:.2f} ({n:.0f}%)")
i = pd.read_csv(R / "investment_extended.csv")
SC = {"A 实时单一价": "A, price-taker", "B 实时单一价": "B, price-taker", "C 实时单一价": "C, price-taker",
      "A 两部制": "A, two-settlement", "B 两部制": "B, two-settlement"}
i["o"] = i.scenario.map(list(SC).index); i = i.sort_values("o", kind="stable")
hbar([(SC[r.scenario], LAB[r.strategy], r.breakeven_capex_kwh, None) for _, r in i.iterrows()],
     "f5.png", "Break-even capital cost, CNY/kWh\n(15-year life, 6% discount rate, O&M 1.5% a year)", 1180,
     lambda v, n: f"{v:.0f}", ref=800)
print("ok")
