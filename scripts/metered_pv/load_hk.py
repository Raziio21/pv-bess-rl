import sys, pathlib, pandas as pd, numpy as np
base = pathlib.Path(sys.argv[1]) / "Dataset/Time series dataset/PV generation dataset"
files = sorted(list((base/"PV stations without panel level optimizer/Site level dataset").glob("*.csv")) +
               list((base/"PV stations with panel level optimizer/Site level dataset").glob("*.csv")))
info=[]; series={}
for f in files:
    d = pd.read_csv(f, parse_dates=["Time"]).set_index("Time")
    step = d.index.to_series().diff().median()
    g = pd.to_numeric(d["generation(kWh)"], errors="coerce")
    h = g.resample("1h").sum(min_count=1)
    # require full hour coverage
    n = g.resample("1h").count(); need = int(pd.Timedelta("1h")/step)
    h[n < need] = np.nan
    series[f.stem] = h
    info.append(dict(name=f.stem, step=str(step), start=d.index.min(), end=d.index.max(), n=len(d), valid_h=h.notna().sum(), p99=h.quantile(0.995)))
info = pd.DataFrame(info); print(info.to_string())
H = pd.DataFrame(series)
H.to_pickle("hk_hourly_kwh.pkl")
