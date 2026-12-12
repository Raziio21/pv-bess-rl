"""Price regime before and after the reform (added 2026-12-01): spread statistics of the user-side price by period.
Writes results/price_regime.csv. Usage: python price_regime.py DATAROOT"""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1] / "src"))
from pvbess import data
ROOT = pathlib.Path(sys.argv[1]); RES = HERE.parents[1] / "results"
du = data.load_gd(ROOT)
dx = data.load_gd_ext(ROOT)
def stats(p, lab, src):
    day = p.groupby(p.index.normalize())
    h = p.groupby(p.index.hour).mean()
    return dict(period=lab, price=src, days=int(day.ngroups), mean=p.mean(), midday_11_13=h[[11, 12, 13]].mean(), evening_18_20=h[[18, 19, 20]].mean(),
                evening_minus_midday=h[[18, 19, 20]].mean() - h[[11, 12, 13]].mean(), daily_max_minus_min=(day.max() - day.min()).mean(),
                neg_price_share_pct=100 * (p < 0).mean())
rows = [stats(du.loc["2025-01-01":"2025-10-31 23:00", "price"], "Jan-Oct 2025", "user-side RT"),
        stats(du.loc["2025-11-01":"2026-04-30 23:00", "price"], "Nov 2025-Apr 2026", "user-side RT"),
        stats(dx.loc["2026-01-01":"2026-09-16 23:00", "price"], "1 Jan-16 Sep 2026", "nodal reference RT")]
T = pd.DataFrame(rows); T.to_csv(RES / "price_regime.csv", index=False); print(T.round(1).T.to_string())
