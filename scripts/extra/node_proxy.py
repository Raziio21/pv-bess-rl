"""How well the province-wide price stands in for a plant's node (added 7 Dec 2026).
Over 23 Oct – 18 Nov 2026, compares the three 220 kV node series with the exchange's province generator-side DA price
curve, the only province series that overlaps them: hourly correlation, mean price, mean daily max−min spread, the
PV-weighted price ratio, and the perfect-foresight battery value run through the same model as node_check.py.
The node series are not labelled DA or RT, so the comparison is indicative. Writes results/node_proxy.csv.
Usage: python node_proxy.py ROOT"""
import sys, pathlib, numpy as np, pandas as pd
REPO = pathlib.Path(__file__).parents[2]; sys.path.insert(0, str(REPO / "src"))
from pvbess import BatteryParams, EnvParams, baselines, data
from pvbess.data import _align
from pvbess.pvmodel import ac_power_mw
root = pathlib.Path(sys.argv[1])
n = pd.read_csv(root / "data/raw/haolang/gd_three_nodes_20261023_20261121.csv")
n.index = pd.to_datetime(n["date"] + " " + n["hour_label_website"])
N = n.pivot_table(index=n.index, columns="node_name_website", values="lmp_cny_mwh_as_published").loc[:"2026-11-18 23:00"]
x = pd.read_excel(root / "data/collected/gd_generator_side_da_20260917_20261128.xlsx", sheet_name=0, header=6).dropna(subset=["日前价格（元/MWh）"])
x.index = pd.to_datetime(x["运行日"].astype(str).str[:10] + " " + x["时段（北京时间）"].astype(str))
N["Province DA index"] = x["日前价格（元/MWh）"].astype(float).reindex(N.index)
assert N["Province DA index"].notna().all()
w = pd.read_csv(root / "data/raw/openmeteo/zhanjiang.csv", parse_dates=["time"]).set_index("time").reindex(N.index)
pv = _align(ac_power_mw(N.index, w.ghi_era5.fillna(0), w.temp_era5.ffill(), w.wind_era5.ffill(), 21.27, 110.36, ac_mw=100))
pvf = _align(ac_power_mw(N.index, w.ghi_fc_d2, w.temp_fc_d1, w.wind_fc_d1, 21.27, 110.36, ac_mw=100))
bp, ep = BatteryParams(), EnvParams(); idx = N["Province DA index"]; rows = []
for node in N.columns:
    p = N[node]
    df = pd.DataFrame({"price": p, "price_da": p.shift(24).bfill(), "pv_mw": pv, "pv_fcst": pvf, "premium": 0.0,
                       "premium_fcst": 0.0, "ref_weight": pvf}, index=N.index)
    df["price_fcst"] = df["price_da"]; d = df.iloc[24:]
    pf = baselines.perfect_foresight(d, bp, ep); days = len(d) / 24
    daily = p.groupby(p.index.date)
    rows.append(dict(series=node, corr_with_index=float(np.corrcoef(p, idx)[0, 1]), mean_price=p.mean(),
                     daily_spread=float((daily.max() - daily.min()).mean()), pv_ratio=float((p * pv).sum() / pv.sum() / p.mean()),
                     pf_gain_wan_per_30d=baselines.pf_gain(pf) / days * 30 / 1e4))
t = pd.DataFrame(rows); b = t.set_index("series").loc["Province DA index"]
t["pf_value_vs_index"] = t.pf_gain_wan_per_30d / b.pf_gain_wan_per_30d
t["spread_vs_index"] = t.daily_spread / b.daily_spread
t.to_csv(REPO / "results/node_proxy.csv", index=False, encoding="utf-8-sig")
print(t.round(3).to_string(index=False))
