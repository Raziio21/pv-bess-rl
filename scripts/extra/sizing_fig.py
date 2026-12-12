"""Figure: break-even capital cost of the implementable MPC strategy by battery power and duration, for three
metering rules (results/sizing.csv). Usage: python sizing_fig.py OUTDIR"""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "results"
T = pd.read_csv(HERE.parents[1] / "results" / "sizing.csv"); T["k"] = T.k.round(3)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 3, figsize=(14.5 / 2.54, 6.2 / 2.54), sharey=True, constrained_layout=True)
panels = [(1.108, "(a) k = 1/η"), (1.0, "(b) k = 1"), (0.0, "(c) k = 0")]
vmin, vmax = 0, 600
for ax, (k, lab) in zip(axes, panels):
    M = T[T.k == k].pivot(index="power_mw", columns="hours", values="MPC_breakeven").sort_index(ascending=False)
    im = ax.imshow(M.to_numpy(), cmap="Greys", vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 * vmax else "black")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{h:g}" for h in M.columns])
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([f"{p:g}" for p in M.index])
    ax.set_xlabel("Duration, h"); ax.set_title(lab, fontsize=9, loc="left")
    ax.tick_params(length=2)
axes[0].set_ylabel("Power, MW")
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01); cb.set_label("Break-even cost, CNY/kWh"); cb.outline.set_linewidth(0.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Fig_sizing.{ext}", dpi=300)
print("saved", OUT / "Fig_sizing.png")
