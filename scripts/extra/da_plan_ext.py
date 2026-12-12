"""Implementable day-ahead plan valued at day-ahead prices, extended to 17 Sep - 18 Nov 2026 (added 2026-12-01).

Hourly real-time prices are not public after 16 Sep 2026, but the exchange publishes the province generator-side
weighted day-ahead curve. A battery that follows its day-ahead plan is settled almost entirely at day-ahead prices,
so we value the plan of Section 3.3 (D-1 price forecast, plant A, no CfD) with real-time prices set equal to
day-ahead prices ("DA-settled value"). The proxy is first compared with the full two-settlement value on the main
sample, then applied to the extension. PV output and forecast: same pvlib model and Open-Meteo weather.
Usage: python da_plan_ext.py DATAROOT
"""
import sys, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
ROOT = pathlib.Path(sys.argv[1])
import exp
from pvbess import EnvParams, BatteryParams, twosettle
from pvbess.pvmodel import ac_power_mw
from pvbess.data import CITIES, _align

bp, ep = BatteryParams(), EnvParams()
DEG = []
net = lambda r: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"])


def value(d, method="naive"):
    """Daily battery value (with minus without battery) of the day-ahead plan."""
    a = twosettle.run(d, bp, ep, method)
    b = twosettle.run(d, bp, ep, method, with_battery=False)
    g = (net(a) - net(b)).groupby(d.index.normalize()).sum()
    DEG.append(a["deg_cost"].groupby(d.index.normalize()).sum())
    cyc = a["p_bat_mw"].abs().groupby(d.index.normalize()).sum() / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min))
    return g, cyc


# ---- main sample: true two-settlement value and DA-settled proxy ----
df, P, V, split, _, _ = exp.prepare(ROOT, plant="A", price_source="ext", strike=453.0, ratio=0.0, ep=ep)
d = df.loc["2026-01-01":"2026-09-16 23:00"].copy()
true_v, _ = value(d)
dp = d.copy(); dp["price"] = dp["price_da"]
prox_v, prox_c = value(dp)
prox_pf, _ = value(dp, "perfect")

# ---- extension: exchange generator-side weighted DA curve ----
x = pd.read_excel(HERE.parents[1] / "data/collected/gd_generator_side_da_20260917_20261128.xlsx", sheet_name=0, header=6)
x.columns = ["day", "hour", "da", "rt"]
x = x.dropna(subset=["day"])
x.index = pd.to_datetime(x["day"].astype(str).str[:10] + " " + x["hour"].astype(str))
da = x["da"].astype(float)
w = pd.read_csv(ROOT / "data/raw/openmeteo/zhanjiang.csv", parse_dates=["time"]).set_index("time")
lat, lon = CITIES["zhanjiang"]
e = pd.DataFrame({"price_da": da}).join(w, how="inner").loc["2026-09-17":"2026-11-18 23:00"]
assert e[["ghi_era5", "ghi_fc_d2", "price_da"]].notna().all().all() and len(e) % 24 == 0, (len(e), e.isna().sum())
e["pv_mw"] = _align(ac_power_mw(e.index, e["ghi_era5"], e["temp_era5"], e["wind_era5"], lat, lon, ac_mw=100.0))
e["pv_fcst"] = _align(ac_power_mw(e.index, e["ghi_fc_d2"], e["temp_fc_d1"], e["wind_fc_d1"], lat, lon, ac_mw=100.0))
e["price"] = e["price_da"]; e["price_fcst"] = e["price_da"]; e["premium"] = 0.0; e["premium_fcst"] = 0.0
ext_v, ext_c = value(e[["price", "price_da", "price_fcst", "pv_mw", "pv_fcst", "premium", "premium_fcst"]])
ext_pf, _ = value(e[["price", "price_da", "price_fcst", "pv_mw", "pv_fcst", "premium", "premium_fcst"]], "perfect")

# calibration of the two DA definitions on the five overlapping days (same plan, both series)
h = pd.read_csv(ROOT / "data/raw/haolang/gd_province_hourly_20260524_20261025.csv")
h.index = pd.to_datetime(h["date"] + " " + h["source_hour_label"])
ov = e.loc["2026-09-17":"2026-09-21 23:00"].copy()
ov2 = ov.copy(); ov2["price_da"] = h["day_ahead_CNY_per_MWh"].reindex(ov.index).to_numpy()
ov2["price"] = ov2["price_da"]; ov2["price_fcst"] = ov2["price_da"]
cols = ["price", "price_da", "price_fcst", "pv_mw", "pv_fcst", "premium", "premium_fcst"]
cal = value(ov2[cols])[0].sum() / value(ov[cols])[0].sum()

daily = pd.concat([pd.DataFrame({"true_two_settlement": true_v, "da_settled": prox_v, "da_settled_perfect_da": prox_pf, "cycles": prox_c, "series": "nodal reference (paper)"}),
                   pd.DataFrame({"da_settled": ext_v, "da_settled_perfect_da": ext_pf, "cycles": ext_c, "series": "exchange generator-side weighted DA"})])
daily.to_csv(HERE.parents[1] / "results" / "da_plan_ext_daily.csv")
per = {"Jan-Apr": ("2026-01-01", "2026-04-30"), "May-16 Sep": ("2026-05-01", "2026-09-16"),
       "Main sample (1 Jan-16 Sep)": ("2026-01-01", "2026-09-16"), "17 Sep-18 Nov": ("2026-09-17", "2026-11-18"),
       "1 Jan-18 Nov": ("2026-01-01", "2026-11-18")}
rows = []
for name, (a, b) in per.items():
    s = daily.loc[a:b]
    rows.append(dict(period=name, days=len(s), true_cny_day=s.true_two_settlement.mean() if s.true_two_settlement.notna().all() else np.nan,
                     da_settled_cny_day=s.da_settled.mean(), da_settled_perfect_cny_day=s.da_settled_perfect_da.mean(),
                     cycles_day=s.cycles.mean(), da_settled_million_yr=s.da_settled.mean() * 365 / 1e6))
T = pd.DataFrame(rows)
T.to_csv(HERE.parents[1] / "results" / "da_plan_ext.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
print("true two-settlement, main sample, million CNY/yr: %.3f; proxy %.3f; daily corr %.3f" %
      (true_v.mean() * 365 / 1e6, prox_v.mean() * 365 / 1e6, np.corrcoef(true_v, prox_v)[0, 1]))
print("calibration ratio (nodal reference / exchange weighted, 17-21 Sep): %.3f" % cal)
mix = (true_v.sum() + ext_v.sum()) / (len(true_v) + len(ext_v)) * 365 / 1e6
print("1 Jan-18 Nov, true value to 16 Sep + DA-settled value after: %.3f million CNY/yr over %d days" % (mix, len(true_v) + len(ext_v)))
print("same with extension adjusted by calibration ratio: %.3f" % ((true_v.sum() + cal * ext_v.sum()) / (len(true_v) + len(ext_v)) * 365 / 1e6))

ANN = lambda r, n=15: (1 - (1 + r) ** -n) / r
be = lambda gross, r=0.06: gross * ANN(r) / (1 + 0.015 * ANN(r)) / 40000
deg_main, deg_ext = DEG[0], DEG[3]
g_main = (true_v.sum() + deg_main.sum()) / len(true_v) * 365
g_all = (true_v.sum() + deg_main.sum() + ext_v.sum() + deg_ext.sum()) / (len(true_v) + len(ext_v)) * 365
print("gross main %.3f M, break-even 6%% %.0f (4%% %.0f, 8%% %.0f)" % (g_main / 1e6, be(g_main), be(g_main, .04), be(g_main, .08)))
print("gross 322 d %.3f M, break-even 6%% %.0f (4%% %.0f, 8%% %.0f)" % (g_all / 1e6, be(g_all), be(g_all, .04), be(g_all, .08)))
pd.DataFrame([dict(sample="main", days=len(true_v), net=true_v.mean()*365/1e6, gross=g_main/1e6, be4=be(g_main,.04), be6=be(g_main), be8=be(g_main,.08)),
              dict(sample="1 Jan-18 Nov", days=len(true_v)+len(ext_v), net=mix, gross=g_all/1e6, be4=be(g_all,.04), be6=be(g_all), be8=be(g_all,.08))]).to_csv(HERE.parents[1] / "results" / "da_plan_ext_breakeven.csv", index=False)
