"""Calendar-year composite of the implementable day-ahead plan (added 2026-12-01).

No twelve consecutive months of hourly prices exist after the reform, but every calendar month is covered once:
  1 Jan - 16 Sep 2026   generator-side nodal reference prices (main sample), full two-settlement value
  17 Sep - 18 Nov 2026  exchange generator-side weighted DA curve, DA-settled value (da_plan_ext.py)
  19 Nov - 31 Dec 2025  user-side unified price (comparison sample), full two-settlement value
The last segment uses a different price definition and an earlier year. It is reported raw and scaled by the ratio of
the two definitions on their overlap (1 Jan - 30 Apr 2026, same plan, same weather). Plant A, no CfD, D-1 price forecast.
Writes results/calendar_year_monthly.csv and results/calendar_year.csv.
Usage: python calendar_year.py DATAROOT
"""
import sys, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
ROOT = pathlib.Path(sys.argv[1]); RES = HERE.parents[1] / "results"
import exp
from pvbess import EnvParams, BatteryParams, twosettle

bp, ep = BatteryParams(), EnvParams()
net = lambda r: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"])

def daily(d):
    a = twosettle.run(d, bp, ep, "naive"); b = twosettle.run(d, bp, ep, "naive", with_battery=False)
    day = d.index.normalize()
    return pd.DataFrame({"net": (net(a) - net(b)).groupby(day).sum(), "deg": a["deg_cost"].groupby(day).sum()})

dx, *_ = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.0, ep=ep)
du, *_ = exp.prepare(ROOT, plant="A", price_source="usp", strike=453.0, ratio=0.0, ep=ep)
main = daily(dx.loc["2026-01-01":"2026-09-16 23:00"]); main["segment"] = "2026 main sample, nodal reference, two-settlement"
x = pd.read_csv(RES / "da_plan_ext_daily.csv", index_col=0, parse_dates=True)
x = x[x.series == "exchange generator-side weighted DA"]
# degradation of the extension: same cycling cost per cycle as the main sample
dpc = main["deg"].sum() / pd.read_csv(RES / "da_plan_ext_daily.csv", index_col=0, parse_dates=True).loc["2026-01-01":"2026-09-16", "cycles"].sum()
ext = pd.DataFrame({"net": x["da_settled"], "deg": x["cycles"] * dpc}); ext["segment"] = "2026 extension, exchange DA curve, DA-settled"
dec = daily(du.loc["2025-11-19":"2025-12-31 23:00"]); dec["segment"] = "2025 comparison sample, user-side price, two-settlement"
ov_u = daily(du.loc["2026-01-01":"2026-04-30 23:00"]); ov_x = main.loc["2026-01-01":"2026-04-30"]
cal = ov_x["net"].sum() / ov_u["net"].sum()
D = pd.concat([main, ext, dec]); D["net_cal"] = D["net"] * np.where(D.segment.str.startswith("2025"), cal, 1.0)
D["gross"] = D["net"] + D["deg"]; D["gross_cal"] = D["net_cal"] + D["deg"]
assert len(D) == 365 and D.index.dayofyear.nunique() == 365, len(D)
D.to_csv(RES / "calendar_year_daily.csv")
D["month"] = D.index.month
M = D.groupby("month").agg(days=("net", "size"), net_cny_day=("net", "mean"), net_cal_cny_day=("net_cal", "mean"), segment=("segment", lambda s: " + ".join(sorted(set(s)))))
M.to_csv(RES / "calendar_year_monthly.csv")
ANN = lambda r, n=15: (1 - (1 + r) ** -n) / r
be = lambda g, r: g * ANN(r) / (1 + 0.015 * ANN(r)) / 40000
rows = []
for lab, cn, cg in (("raw", "net", "gross"), ("December scaled to nodal definition", "net_cal", "gross_cal")):
    g = D[cg].sum()
    rows.append(dict(variant=lab, days=len(D), net_million=D[cn].sum() / 1e6, gross_million=g / 1e6, be4=be(g, .04), be6=be(g, .06), be8=be(g, .08)))
g0 = (main["net"] + main["deg"]).mean() * 365
rows.append(dict(variant="main sample annualised linearly (for comparison)", days=len(main), net_million=main["net"].mean() * 365 / 1e6, gross_million=g0 / 1e6, be4=be(g0, .04), be6=be(g0, .06), be8=be(g0, .08)))
T = pd.DataFrame(rows); T["calibration_ratio"] = cal
T.to_csv(RES / "calendar_year.csv", index=False)
pd.set_option("display.width", 250)
print(M.round(0).to_string()); print(T.round(3).to_string(index=False))
