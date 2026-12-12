"""Day-ahead arbitrage index for the unobserved autumn months (added 2026-11-28).

For each day, the value of perfect-foresight day-ahead arbitrage for the paper's battery
(20 MW / 40 MWh, 10-90% SOC, 95% one-way efficiency, 60 CNY/MWh throughput cost, cyclic SOC).
Main sample: the province nodal reference DA price used in the paper (GD-Spot, then haolang).
17 Sep - 28 Nov 2026: the exchange's province generator-side weighted DA price
(data/collected/gd_generator_side_da_20260917_20261128.xlsx, compiled by J. Wen).
The third-party DA series is constant (658.6) from 22 Sep and is not used after 21 Sep.
Usage: python scripts/extra/da_index.py <data root>
Writes results/da_index_daily.csv and results/da_index_monthly.csv.
"""
import sys, pathlib
import numpy as np, pandas as pd
from scipy.optimize import linprog

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.')
HERE = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / 'src'))
from pvbess.data import load_gd_ext

P, E_LO, E_HI, S0, ETA, DEG = 20.0, 4.0, 36.0, 20.0, 0.95, 60.0


def day_value(p):
    p = np.asarray(p, float); n = len(p)
    if n != 24 or np.isnan(p).any():
        return np.nan
    L = np.tril(np.ones((n, n)))
    A = np.hstack([ETA * L, -L / ETA])
    r = linprog(np.r_[p + DEG, -p + DEG], A_ub=np.vstack([A, -A]),
                b_ub=np.r_[np.full(n, E_HI - S0), np.full(n, S0 - E_LO)],
                A_eq=np.r_[ETA * np.ones(n), -np.ones(n) / ETA][None, :], b_eq=[0],
                bounds=[(0, P)] * (2 * n), method='highs')
    return -r.fun


def daily(s):
    return s.groupby(s.index.normalize()).apply(lambda g: day_value(g.values))


df = load_gd_ext(ROOT)
old = df['price_da'].loc['2026-01-01':'2026-09-16 23:00']
x = pd.read_excel(HERE / 'data/collected/gd_generator_side_da_20260917_20261128.xlsx', sheet_name=0, header=6)
x.columns = ['day', 'hour', 'da', 'rt']
x = x.dropna(subset=['day'])
x.index = pd.to_datetime(x['day'].astype(str).str[:10] + ' ' + x['hour'].astype(str))
new = x['da'].astype(float)
h = pd.read_csv(ROOT / 'data/raw/haolang/gd_province_hourly_20260524_20261025.csv')
h.index = pd.to_datetime(h['date'] + ' ' + h['source_hour_label'])
cal_old = h['day_ahead_CNY_per_MWh'].loc['2026-09-17':'2026-09-21 23:00']

vo, vn = daily(old), daily(new)
cal = (daily(cal_old) / vn.loc['2026-09-17':'2026-09-21']).mean()
lvl = cal_old.resample('D').mean() / new.loc['2026-09-17':'2026-09-21'].resample('D').mean()
out = pd.DataFrame({'value_cny_day': pd.concat([vo, vn]),
                    'series': ['nodal reference DA (paper)'] * len(vo) + ['exchange generator-side weighted DA'] * len(vn)})
out.to_csv(HERE / 'results/da_index_daily.csv')
per = out.index.to_series().apply(lambda d: d.strftime('%Y-%m') + ('a' if d.strftime('%Y-%m') == '2026-09' and d.day <= 16 else ('b' if d.strftime('%Y-%m') == '2026-09' else '')))
m = out.groupby(per.values).agg(mean_cny_day=('value_cny_day', 'mean'), days=('value_cny_day', 'count'), series=('series', 'first'))
m['adjusted_to_paper_definition'] = np.where(m.series.str.startswith('exchange'), m.mean_cny_day * cal, m.mean_cny_day)
m.to_csv(HERE / 'results/da_index_monthly.csv')
print(m.round(0).to_string())
print(f'calibration (17-21 Sep): index ratio {cal:.3f}; price level ratio {lvl.min():.3f}-{lvl.max():.3f}')
print(f'Jan-Apr {vo.loc["2026-01":"2026-04"].mean():.0f}; May-16 Sep {vo.loc["2026-05":"2026-09-16"].mean():.0f}; '
      f'17 Sep-28 Nov {vn.mean():.0f} (adjusted {vn.mean() * cal:.0f})')
