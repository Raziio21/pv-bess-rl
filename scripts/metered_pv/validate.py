"""Compare simulated PV (pvlib/PVWatts, as in the paper) with measured HKUST fleet output."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/pv-bess-rl/src")
from pvbess.pvmodel import ac_power_mw
HK = pathlib.Path(sys.argv[1]) / "Dataset/Time series dataset"
LAT, LON = 22.3363, 114.2634
H = pd.read_pickle("hk_hourly_kwh.pkl")
hourly_files = {"CYT (Station 1)","CYT (Station 2)","SQ10","SQ11","SQ12","SQ13","SQ14","SQ15","SQ16","SQ17","SQ19","SQ8","SQ9",
                "Tower A","Zone L1(Station 2)","SQ18","SQ Block Q","Zone L1 (Station 1)"}
cols = [c for c in H.columns if c not in hourly_files and "Flexible" not in c and "Phrase" not in c]
N = H[cols] / H[cols].quantile(0.995)
cnt = N.notna().sum(axis=1)
fleet = N.mean(axis=1).where(cnt >= 15).clip(lower=0)
fleet.index = fleet.index + pd.Timedelta("1h")          # period-start -> period-end label (model convention)
fleet = fleet.loc["2022-01-01 01:00":"2024-01-01 00:00"]
print("fleet stations used:", len(cols), "hours valid:", fleet.notna().sum(), "of", len(fleet))
def met(var, col):
    out = []
    for y in (2022, 2023):
        d = pd.read_csv(HK / f"Meteorological dataset/{var}/{var}_{y}.csv")
        d.index = pd.to_datetime(d["Time"], format="%Y/%m/%d %H:%M")
        s = pd.to_numeric(d[col], errors="coerce")
        out.append(s)
    s = pd.concat(out)
    h = s.resample("1h", label="right", closed="left").mean()     # mean of previous hour, end-labelled
    n = s.resample("1h", label="right", closed="left").count(); h[n < 45] = np.nan
    return h
ghi = met("Irradiance", "Irradiance (W/m2)"); tmp = met("Temperature", "Temp (Degree Celsius)"); wnd = met("Wind", "Wind Speed (m/s)")
W = pd.concat({"ghi": ghi, "temp": tmp, "wind": wnd}, axis=1).loc[fleet.index[0]:fleet.index[-1]]
W["ghi"] = W["ghi"] - W["ghi"].between_time("00:00", "03:00").median()   # remove night offset of pyranometer
ok = W.notna().all(axis=1) & fleet.reindex(W.index).notna()
print("hours with fleet+weather:", ok.sum())
idx = W.index[ok]
res = {}
for lab, kw in (("model, 20° south (paper)", {}), ("model, 10° south", dict(tilt=10.0))):
    p = ac_power_mw(idx, W.loc[idx, "ghi"], W.loc[idx, "temp"], W.loc[idx, "wind"], LAT, LON, ac_mw=1.0, **kw)
    res[lab] = pd.Series(p, index=idx)
meas = fleet.reindex(idx)
rows = []
for lab, m in res.items():
    s = m * meas.sum() / m.sum()                      # energy-matched
    day = (meas.resample("D").sum(), s.resample("D").sum())
    dl = meas > 0.02
    rows.append(dict(model=lab,
        r_hourly=np.corrcoef(meas, s)[0, 1],
        nrmse_hourly_pct=100 * np.sqrt(((meas - s) ** 2)[dl].mean()) / meas[dl].mean(),
        r_daily=np.corrcoef(*day)[0, 1],
        nrmse_daily_pct=100 * np.sqrt(((day[0] - day[1]) ** 2).mean()) / day[0].mean(),
        monthly_ratio_range=f"{(meas.resample('MS').sum()/s.resample('MS').sum()).min():.2f}-{(meas.resample('MS').sum()/s.resample('MS').sum()).max():.2f}",
        peak_hour_meas=int(meas.groupby(meas.index.hour).mean().idxmax()), peak_hour_model=int(s.groupby(s.index.hour).mean().idxmax())))
V = pd.DataFrame(rows); print(V.round(3).to_string(index=False))
V.to_csv("validation.csv", index=False)
prof = pd.DataFrame({"measured": meas.groupby(meas.index.hour).mean()} | {k: (v * meas.sum() / v.sum()).groupby(v.index.hour).mean() for k, v in res.items()})
print(prof.round(3).loc[5:20].to_string())
prof.to_csv("diurnal.csv")
fleet.to_pickle("fleet_end.pkl"); W.to_pickle("weather.pkl")
for k, v in res.items(): v.to_pickle(f"model_{'20' if '20' in k else '10'}.pkl")
