"""A learned day-ahead price forecast that uses only information available at the bid gate (D-1 morning).
Features for hour h of day D: DA price of D-1, D-2 and D-7 at h; D-1 daily mean/min/max; plant PV forecast for D
(ICON d2) at h and its daily total, and the change in daily total from D-1; hour; workday/holiday flags of D and D-1;
month. Model: gradient-boosted trees, expanding window, retrained weekly from at least 90 days of history.
Usage: python da_forecast.py DATAROOT OUT.csv"""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))
from pvbess import data
import chinese_calendar as cc
from sklearn.ensemble import HistGradientBoostingRegressor

df = data.load_gd_ext(sys.argv[1])
da = df["price_da"].copy()
day = df.index.normalize()
X = pd.DataFrame(index=df.index)
for L in (1, 2, 7):
    X[f"lag{L}"] = da.shift(24 * L)
dm = da.groupby(day).agg(["mean", "min", "max"])
for c in ("mean", "min", "max"):
    X[f"d1_{c}"] = (dm[c].shift(1)).reindex(day).to_numpy()
X["pvf"] = df["pv_fcst"]
pvd = df["pv_fcst"].groupby(day).sum()
X["pvf_day"] = pvd.reindex(day).to_numpy()
X["pvf_day_chg"] = (pvd - pvd.shift(1)).reindex(day).to_numpy()
X["hour"] = df.index.hour
dates = pd.Series(day.date, index=df.index)
X["workday"] = dates.map(cc.is_workday).astype(int)
X["workday_prev"] = (dates - pd.Timedelta(days=1)).map(cc.is_workday).astype(int)
X["holiday"] = dates.map(cc.is_holiday).astype(int)
X["month"] = df.index.month
if len(sys.argv) > 3 and sys.argv[3] == "boundary":   # adds the exchange's D-1 boundary forecasts (to 2026-04-30 only)
    b = pd.read_csv(pathlib.Path(sys.argv[1]) / "data/raw/gd_spot/gd_spot_dataset/data/market/boundary_forecast_d1.csv")
    b.index = pd.to_datetime(b["date"] + " " + b["hour_hhmm"])
    for c in ("load_forecast_mw", "net_load_forecast_mw", "pv_forecast_mw", "wind_forecast_mw", "hydro_forecast_mw",
              "intra_a_source_forecast_mw", "intra_b_source_forecast_mw", "reserve_up_forecast_mw", "maint_cap_market_mw"):
        X[c] = b[c].reindex(df.index)
    X = X[df.index < "2026-05-01"]; df = df[df.index < "2026-05-01"]; da = da[df.index]; day = df.index.normalize()
y = da
fc = pd.Series(np.nan, index=df.index)
udays = pd.Index(day.unique())
start = udays[0] + pd.Timedelta(days=97)
model = None
for i, D in enumerate(udays):
    if D < start:
        continue
    if model is None or (D - last_fit).days >= 7:
        tr = (day < D - pd.Timedelta(days=1)) & X.notna().all(axis=1) & y.notna()   # targets up to D-2 are certainly known; D-1 too, but stay conservative
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
        model.fit(X[tr], y[tr]); last_fit = D
    m = day == D
    if X[m].notna().all(axis=1).all():
        fc[m] = model.predict(X[m])
naive = da.shift(24); week = 0.5 * (da.shift(24) + da.shift(168))
fc = fc.fillna(naive)
win = (df.index >= "2026-01-01") & (df.index < "2026-09-17") & da.notna()
print("evaluation hours:", int(win.sum()))
def mae(f): return float((f[win] - da[win]).abs().mean())
def corr_shape(f):   # within-day correlation of forecast and actual, averaged over days
    z = pd.DataFrame({"f": f[win], "a": da[win]}); return float(z.groupby(z.index.normalize()).apply(lambda g: g.f.corr(g.a)).mean())
rep = pd.DataFrame({"MAE (CNY/MWh)": [mae(naive), mae(week), mae(fc)], "mean within-day corr": [corr_shape(naive), corr_shape(week), corr_shape(fc)]},
                   index=["D-1 (naive)", "D-1/D-7 average", "learned (GBM)"])
print(rep.round(3).to_string())
rep.to_csv(pathlib.Path(__file__).parents[2] / "results" / ("da_forecast_skill_boundary.csv" if len(sys.argv) > 3 else "da_forecast_skill.csv"), encoding="utf-8-sig")
pd.DataFrame({"time": df.index, "price_da_fc": fc.to_numpy()}).to_csv(sys.argv[2], index=False)
