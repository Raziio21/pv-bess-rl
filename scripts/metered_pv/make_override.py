import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/pv-bess-rl/src")
from pvbess import data
df = data.load_gd_ext("/home/claude/pv-bess-rl")
win = df.loc["2026-01-01 00:00":"2026-09-16 23:00"]
fleet = pd.read_pickle("fleet_end.pkl")
fleet.index = fleet.index - pd.Timedelta("1h")    # back to hour-beginning labels, the market convention (see data._align)
rows = []
for y in (2022, 2023):
    idx = win.index
    src = idx.map(lambda t: t.replace(year=y))
    meas = pd.Series(fleet.reindex(src).to_numpy(), index=idx).interpolate(limit=3).fillna(0.0)
    scale = win["pv_mw"].sum() / meas.sum()
    pv = (meas * scale).clip(0, 100)
    fc = pv.shift(24).bfill()                      # persistence forecast: same hour yesterday
    pd.DataFrame({"time": idx, "pv_mw": pv.values, "pv_fcst": fc.values}).to_csv(f"override_{y}.csv", index=False)
    rows.append(dict(year=y, scale_MW_per_unit=scale, energy_sim_GWh=win["pv_mw"].sum()/1e3, energy_meas_GWh=pv.sum()/1e3,
                     peak_sim=win["pv_mw"].max(), peak_meas=pv.max(), hours_at_cap_sim=(win["pv_mw"]>=99.9).sum(), hours_at_cap_meas=(pv>=99.9).sum(),
                     daily_cv_sim=win["pv_mw"].resample("D").sum().std()/win["pv_mw"].resample("D").sum().mean(),
                     daily_cv_meas=pv.resample("D").sum().std()/pv.resample("D").sum().mean(),
                     corr_with_sim_hourly=np.corrcoef(pv, win["pv_mw"])[0,1],
                     fc_err_sim_nmae=(win["pv_fcst"]-win["pv_mw"]).abs().sum()/win["pv_mw"].sum(),
                     fc_err_meas_nmae=(fc-pv).abs().sum()/pv.sum()))
S = pd.DataFrame(rows); print(S.round(3).T.to_string()); S.to_csv("override_stats.csv", index=False)

for y in (2022, 2023):
    o = pd.read_csv(f"override_{y}.csv"); o["pv_fcst"] = o["pv_mw"]; o.to_csv(f"override_{y}_pf.csv", index=False)
