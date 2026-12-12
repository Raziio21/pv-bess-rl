"""Province PV fleet profile check (item: is the simulated plant's timing and shape consistent with Guangdong PV?).

The Guangdong dispatch centre's day-ahead forecast of system PV output (GD-Spot boundary_forecast_d1.pv_forecast_mw,
Jan 2025-Apr 2026, market hour labels) is the only Guangdong PV series in the data. It is a forecast of the whole fleet,
not metered output of one plant, so it is spatially smoothed. We use it (1) to check the hour labels and shape of the
simulated plant, and (2) as an alternative output profile in the comparison sample.

Outputs: results/fleet_profile_check.csv, results/fleet_diurnal.csv, and two override files for factorial.py:
  fleet_override.csv   fleet profile scaled to the simulated plant's energy; forecast = output (the series is a forecast)
  sim_pf_override.csv  simulated output with a perfect PV forecast, the like-for-like benchmark for the fleet run
Usage: python scripts/extra/fleet_profile.py ROOT OUTDIR
"""
import sys, pathlib, numpy as np, pandas as pd
root = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / "src"))
from pvbess import data

df = data.load_gd(root)
b = pd.read_csv(root / "data/raw/gd_spot/gd_spot_dataset/data/market/boundary_forecast_d1.csv"); b.index = data._idx(b)
fleet = b["pv_forecast_mw"].reindex(df.index).astype(float)
# remove fleet growth: divide by a centred 61-day rolling maximum of the daily peak
cap = fleet.resample("D").max().rolling(61, center=True, min_periods=15).max()
capf = cap.reindex(fleet.index.normalize()).to_numpy()
fn = pd.Series(fleet.to_numpy() / capf, index=fleet.index).fillna(0.0)
fn[fn < 0.005] = 0.0                                   # night-time residue of the forecast product

def centroid(s):
    g = s.groupby(s.index.hour).mean(); return float((g.index * g).sum() / g.sum())
def stats(lab, sl):
    f, s, sf = fn.loc[sl], df["pv_mw"].loc[sl], df["pv_fcst"].loc[sl]
    fd, sd, sfd = f.resample("D").sum(), s.resample("D").sum(), sf.resample("D").sum()
    gf, gs = f.groupby(f.index.hour).mean(), s.groupby(s.index.hour).mean()
    gf, gs = gf / gf.max(), gs / gs.max()
    return dict(period=lab, hours=len(f), corr_hourly=np.corrcoef(f, s)[0, 1], corr_hourly_fc=np.corrcoef(f, sf)[0, 1],
                corr_daily=np.corrcoef(fd, sd)[0, 1], corr_daily_fc=np.corrcoef(fd, sfd)[0, 1],
                cv_daily_fleet=fd.std() / fd.mean(), cv_daily_sim=sd.std() / sd.mean(),
                max_profile_gap=float((gf - gs).abs().max()), peak_hour_fleet=int(gf.idxmax()), peak_hour_sim=int(gs.idxmax()),
                centroid_fleet=centroid(f), centroid_sim=centroid(s),
                fleet_peak_mw=float(fleet.loc[sl].max()), fleet_growth=float(cap.loc[sl].iloc[-1] / cap.loc[sl].iloc[0]))
rows = [stats("Jan 2025-Apr 2026", slice("2025-01-01", "2026-04-30 23:00")),
        stats("Comparison sample (Nov 2025-Apr 2026)", slice("2025-11-01", "2026-04-30 23:00"))]
# the same statistics with the simulated series shifted by one hour either way: which hour label fits the fleet best?
for sh in (-1, 0, 1):
    s = df["pv_mw"].shift(sh).fillna(0.0)
    rows.append(dict(period=f"label test: simulated shifted {sh:+d} h", hours=len(s), corr_hourly=np.corrcoef(fn, s)[0, 1], centroid_sim=centroid(s), centroid_fleet=centroid(fn)))
S = pd.DataFrame(rows); S.to_csv(root / "results/fleet_profile_check.csv", index=False)
print(S.round(3).T.to_string())
g = pd.DataFrame({"fleet": fn.groupby(fn.index.hour).mean(), "sim": df["pv_mw"].groupby(df.index.hour).mean() / 100,
                  "price_rt": df["price"].groupby(df.index.hour).mean(), "price_da": df["price_da"].groupby(df.index.hour).mean()})
g.to_csv(root / "results/fleet_diurnal.csv"); print(g.round(3).to_string())

win = slice("2025-11-01", "2026-04-30 23:00")
scale = df["pv_mw"].loc[win].sum() / fn.loc[win].sum()
pv = (fn * scale).clip(0, 100)
pd.DataFrame({"time": df.index, "pv_mw": pv.values, "pv_fcst": pv.values}).to_csv(out / "fleet_override.csv", index=False)
pd.DataFrame({"time": df.index, "pv_mw": df["pv_mw"].values, "pv_fcst": df["pv_mw"].values}).to_csv(out / "sim_pf_override.csv", index=False)
print("scale MW per unit", round(scale, 2), "fleet peak after scaling", round(pv.loc[win].max(), 1), "hours at cap", int((pv.loc[win] >= 99.9).sum()),
      "| sim hours at cap", int((df['pv_mw'].loc[win] >= 99.9).sum()))
