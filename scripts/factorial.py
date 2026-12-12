"""全因子制度对照实验（论文第 4.x 节）。

三个制度因子，其余一切（光伏曲线、电池、价格、策略）保持不变：
  CfD    off：不纳入机制（比例 0）；on：机制电价 453 元/MWh、机制电量比例 0.5、官方月度参考价
  结算   PT：实时单一价（价格接受者）；TS：日前/实时两部制（报量报价）
  计量   k=1：储能放电计入机制电量（同一关口净上网）；k=0：只计光伏直接上网电量
CfD off 时 k 无意义，共 6 组。广东实际存在的组合：A=(off,TS)，B=(on,TS,k=?)，C=(on,PT,k=?)；
(off,PT) 与 k 未定的组合标为反事实/待核实。

另做"机制电量比例—储能价值"曲线：ratio ∈ {0, .25, .5, .75, 1}，k ∈ {1, 0}，价格接受者。
储能价值 = 同一制度下有储能与无储能的净收益之差（扣退化）。

用法：python scripts/factorial.py 数据根目录 [ext|usp] [进程数]
  ext（主样本）：全省节点参考价，2026-01-01 至 2026-09-16
  usp（对照）  ：用户侧统一结算点价，2025-11-01 至 2026-04-30
"""
import sys, pathlib
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "src"))
ROOT = sys.argv[1]
SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "ext"
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 4
import os
WIN = {"ext": ("2026-01-01", "2026-09-17"), "usp": ("2025-11-01", "2026-05-01")}[SAMPLE]
if os.environ.get("PVBESS_WIN"):
    WIN = tuple(os.environ["PVBESS_WIN"].split(","))
DA_METHOD = os.environ.get("PVBESS_DA_METHOD", "naive")
DA_FC = os.environ.get("PVBESS_DA_FC")   # CSV：time, price_da_fc
STRIKE = 453.0


def _setup(ratio, k):
    import exp
    from pvbess import EnvParams
    ep = EnvParams(bess_export_counts=float(k))
    df, P, V, split, bp, ep = exp.prepare(ROOT, plant="A", price_source=SAMPLE, strike=STRIKE, ratio=ratio, ep=ep)
    if DA_FC:
        fc = pd.read_csv(DA_FC, parse_dates=["time"]).set_index("time")["price_da_fc"]
        df["price_da_fc"] = fc.reindex(df.index).fillna(df["price_da"].shift(24)).bfill().to_numpy()
    lo, hi = df.index.searchsorted(pd.Timestamp(WIN[0])), df.index.searchsorted(pd.Timestamp(WIN[1]))
    return df, P, V, bp, ep, lo, hi


def _net(r):
    return float((r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).sum())


def run_cell(cell):
    """cell = (cfd, mode, k, ratio)。返回各策略的储能价值等指标。"""
    from pvbess import baselines, twosettle
    cfd, mode, k, ratio = cell
    df, P, V, bp, ep, lo, hi = _setup(ratio if cfd == "on" else 0.0, k)
    d = df.iloc[lo:hi]
    yrs = len(d) / 8760
    out = []
    nb = baselines.no_battery(d, bp, ep)
    mpc = baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi])
    pf = baselines.perfect_foresight(d, bp, ep)
    if mode == "PT":
        res = {"无储能": nb, "MPC": mpc, "完美预见": pf}
    else:
        res = {"无储能": twosettle.run(d, bp, ep, DA_METHOD, with_battery=False),
               "日前计划（前一日价）": twosettle.run(d, bp, ep, DA_METHOD),
               "日前计划 + 实时 MPC 重调度": twosettle.run(d, bp, ep, DA_METHOD, rt_actions=mpc["p_bat_mw"].to_numpy()),
               "完美预见（实时价）": pf}
    if os.environ.get("PVBESS_DAILY"):    # 逐日净收益，供块自助法使用
        dd = pathlib.Path(os.environ["PVBESS_DAILY"]); dd.mkdir(parents=True, exist_ok=True)
        daily = pd.DataFrame({s: (r["revenue"] + r["cfd_accrual"] - r["deg_cost"]).groupby(d.index.normalize()).sum()
                              for s, r in res.items()})
        if mode == "PT":
            daily["无储能"] = (nb["revenue"] + nb["cfd_accrual"] - nb["deg_cost"]).groupby(d.index.normalize()).sum()
        daily.to_pickle(dd / f"{cfd}_{mode}_k{k}_r{ratio}.pkl")
    base = _net(res["无储能"])
    prem = float(d["premium"].mean())
    for s, r in res.items():
        ch = float((-r["p_bat_mw"].clip(upper=0)).sum())
        pv_ch = float(np.minimum(-r["p_bat_mw"].clip(upper=0), d["pv_mw"]).sum())
        bvalue = (baselines.pf_gain(r) if s.startswith("完美预见") else _net(r) - base) / yrs   # PF against a no-battery plant with the same information
        out.append(dict(sample=SAMPLE, cfd=cfd, mode=mode, k=k if cfd == "on" else None, ratio=ratio if cfd == "on" else 0.0,
                        strategy=s, net_wan=_net(r) / yrs / 1e4, bess_value_wan=bvalue / 1e4,
                        cfd_wan=float(r["cfd_accrual"].sum()) / yrs / 1e4,
                        charged_mwh_yr=ch / yrs, pv_charged_mwh_yr=pv_ch / yrs, mean_premium=prem,
                        curtail_pct=100 * float(r["curtail_mw"].sum()) / float(d["pv_mw"].sum()),
                        eq_cycles=float(r["p_bat_mw"].abs().sum()) / (2 * bp.energy_mwh * (bp.soc_max - bp.soc_min)) / yrs))
    return out


if __name__ == "__main__":
    cells = [("off", m, 1, 0.0) for m in ("PT", "TS")]
    cells += [("on", m, k, 0.5) for m in ("PT", "TS") for k in (1, 0)]
    curve = [("on", "PT", k, r) for r in (0.25, 0.75, 1.0) for k in (1, 0)]
    todo = cells + (curve if SAMPLE == "ext" else [])
    with Pool(NPROC) as pool:
        rows = [x for out in pool.map(run_cell, todo, chunksize=1) for x in out]
    t = pd.DataFrame(rows)
    OUT = HERE.parents[0] / "results"
    import os
    t.to_csv(OUT / f"factorial_{SAMPLE}{os.environ.get('PVBESS_TAG', '')}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.drop(columns=["sample"]).round(1).to_string(index=False))
