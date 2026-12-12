"""逐小时手算核对：随机抽 20 个小时，用论文公式逐项重算电费、差价结算、储能退化，与模型输出比对。

覆盖：电站 B（机制电价 453、比例 50%、官方参考价）、两部制、日前计划（前一日价），主样本。
输出 results/hand_check.csv，并在终端打印最大误差。误差应为 0（浮点误差以内）。
用法：python scripts/hand_check.py 数据根目录
"""
import sys, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "src"))
import exp
from pvbess import twosettle

df, P, V, split, bp, ep = exp.prepare(sys.argv[1], plant="B", price_source="ext")
d = df.loc["2026-01-01":"2026-09-16"]
r = twosettle.run(d, bp, ep, "naive")
rng = np.random.default_rng(42)
idx = np.sort(rng.choice(len(d), 20, replace=False))
rows = []
for i in idx:
    t = d.index[i]; x, y = d.iloc[i], r.iloc[i]
    q, qda = y.export_mw, y.q_da                         # 上网电量、日前出清电量（MWh，1 小时）
    energy = qda * x.price_da + (q - qda) * x.price      # 两部制：日前量×日前价 + 偏差×实时价
    cfd = y.counted_export_mw * x.premium                # 差价结算：计入电量 × 比例×(机制价−参考价)
    deg = abs(y.p_bat_mw) * bp.deg_cost_per_mwh          # 退化：吞吐 × 60 元/MWh
    rows.append(dict(time=t, pv_mw=x.pv_mw, export_mwh=q, q_da_mwh=qda, p_da=x.price_da, p_rt=x.price,
                     premium=x.premium, battery_mw=y.p_bat_mw,
                     energy_hand=energy, energy_model=y.revenue, cfd_hand=cfd, cfd_model=y.cfd_accrual,
                     deg_hand=deg, deg_model=y.deg_cost))
h = pd.DataFrame(rows)
out = HERE.parents[0] / "results" / "hand_check.csv"
h.to_csv(out, index=False, encoding="utf-8-sig")
err = max((h.energy_hand - h.energy_model).abs().max(), (h.cfd_hand - h.cfd_model).abs().max(),
          (h.deg_hand - h.deg_model).abs().max())
pd.set_option("display.width", 250)
print(h.round(2).to_string(index=False))
print(f"最大误差 {err:.2e} 元")
assert err < 1e-6
