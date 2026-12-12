import sys, glob, pandas as pd, numpy as np
root = sys.argv[1]
g = f"{root}/data/raw/gd_spot/gd_spot_dataset/data/market"
s = pd.read_csv(f"{g}/legacy_settlement.csv")
s.index = pd.to_datetime(s["date"] + " " + s["hour_hhmm"])
f = pd.read_csv(f"{g}/boundary_forecast_d1.csv"); f.index = pd.to_datetime(f["date"]+" "+f["hour_hhmm"])
print("GD rows", len(s), s.index.min(), s.index.max(), "dup", s.index.duplicated().sum())
full = pd.date_range(s.index.min(), s.index.max(), freq="h"); print("grid gaps", len(full)-len(s))
for c in ["day_ahead_price","real_time_price"]:
    x = s[c]; print(c, "missing%%=%.2f"%(100*x.isna().mean()), "mean=%.1f min=%.1f p5=%.1f med=%.1f p95=%.1f max=%.1f"%(x.mean(),x.min(),x.quantile(.05),x.median(),x.quantile(.95),x.max()),
      "<=0: %.2f%%"%(100*(x<=0).mean()), "<50: %.2f%%"%(100*(x<50).mean()))
miss = s[s[["day_ahead_price","real_time_price"]].isna().any(axis=1)]
print("missing by month:\n", miss.groupby(miss.index.to_period("M")).size().to_string())
for name, m in [("pre 2025-11", s.index < "2025-11-01"), ("post 2025-11", s.index >= "2025-11-01")]:
    d = s[m]; rt = d["real_time_price"]
    dayspread = rt.groupby(d.index.date).agg(lambda x: x.max()-x.min())
    h = rt.groupby(d.index.hour).mean()
    print(name, "n=%d RT mean=%.1f DA mean=%.1f daily spread mean=%.1f  midday(11-14)=%.1f evening(18-21)=%.1f  DA-RT MAE=%.1f"%(
        len(d), rt.mean(), d["day_ahead_price"].mean(), dayspread.mean(), h.loc[11:14].mean(), h.loc[18:21].mean(), (d["day_ahead_price"]-rt).abs().mean()))
pv = f["pv_forecast_mw"]; print("prov PV fcst: max %.0f MW, missing %.2f%%, range %s..%s"%(pv.max(), 100*pv.isna().mean(), f.index.min(), f.index.max()))
j = s.join(pv).dropna()
print("PV-weighted RT price: pre %.1f post %.1f ; time-avg pre %.1f post %.1f"%(
  np.average(j.real_time_price[j.index<"2025-11-01"], weights=j.pv_forecast_mw[j.index<"2025-11-01"]),
  np.average(j.real_time_price[j.index>="2025-11-01"], weights=j.pv_forecast_mw[j.index>="2025-11-01"]),
  j.real_time_price[j.index<"2025-11-01"].mean(), j.real_time_price[j.index>="2025-11-01"].mean()))
# NEM
n = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{root}/data/raw/nem/*.csv"))])
n["SETTLEMENTDATE"] = pd.to_datetime(n["SETTLEMENTDATE"]); n = n.sort_values("SETTLEMENTDATE")
print("\nNEM cols", list(n.columns), "rows", len(n), n.SETTLEMENTDATE.min(), n.SETTLEMENTDATE.max(), "step", n.SETTLEMENTDATE.diff().mode()[0])
r = n["RRP"]; print("RRP mean=%.1f min=%.1f med=%.1f p95=%.1f max=%.1f  neg share=%.1f%%  missing=%d"%(r.mean(), r.min(), r.median(), r.quantile(.95), r.max(), 100*(r<0).mean(), r.isna().sum()))
print("expected rows", 365*288, "per month:", n.groupby(n.SETTLEMENTDATE.dt.to_period("M")).size().to_dict())
