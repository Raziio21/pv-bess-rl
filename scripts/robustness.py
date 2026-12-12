"""稳健性与敏感性分析：一次跑完全部情景，输出 results/robustness.csv 和 results/investment.csv。

用法：python scripts/robustness.py [仓库根目录] [并行进程数]
每个情景比较四种策略：无储能、MPC、MPC+预测、完美预见。
"""
import dataclasses
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import exp
from pvbess import BatteryParams, EnvParams, baselines, economics, settlement

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
POST = ("2025-11-01", "2026-05-01")      # 全面入市后
Y2026 = ("2026-01-01", "2026-05-01")     # 有发电侧实时节点价的时段
TEST = ("2026-02-01", "2026-05-01")


def S(name, group, win=POST, plant="A", bp=None, ep=None, mode="prop", **prep):
    return dict(name=name, group=group, win=win, plant=plant, bp=bp or {}, ep=ep or {}, mode=mode, prep=prep)


SCENARIOS = [
    S("A 新建集中式（无机制）", "主结果"),
    S("B 存量集中式（0.453，50%）", "主结果", plant="B"),
    S("C 新建分布式（0.360，80%）", "主结果", plant="C"),
    S("A 测试期", "主结果", win=TEST),
    S("B 测试期", "主结果", win=TEST, plant="B"),
    S("C 测试期", "主结果", win=TEST, plant="C"),
    S("用户侧结算价", "价格口径", win=Y2026),
    S("发电侧节点价", "价格口径", win=Y2026, price_source="nodal"),
    S("广州", "电站位置", city="guangzhou"),
    S("深圳", "电站位置", city="shenzhen"),
    S("汕头", "电站位置", city="shantou"),
    S("1 小时（20 MW/20 MWh）", "储能时长", bp=dict(energy_mwh=20.0)),
    S("4 小时（20 MW/80 MWh）", "储能时长", bp=dict(energy_mwh=80.0)),
    S("退化成本 0", "退化成本", bp=dict(deg_cost_per_mwh=0.0)),
    S("退化成本 30", "退化成本", bp=dict(deg_cost_per_mwh=30.0)),
    S("退化成本 120", "退化成本", bp=dict(deg_cost_per_mwh=120.0)),
    S("A 允许电网充电", "规则假设", ep=dict(allow_grid_charging=True)),
    S("B 储能放电不计入机制电量", "规则假设", plant="B", ep=dict(bess_export_counts=False)),
    S("C 储能放电不计入机制电量", "规则假设", plant="C", ep=dict(bess_export_counts=False)),
    S("次日日前价 12 点可见", "信息时点", da_publish_hour=12),
    S("次日日前价 23 点可见", "信息时点", da_publish_hour=23),
    S("实时价滞后 2 天可见", "信息时点", lags=(48, 72)),
    S("实时价滞后 3 天可见", "信息时点", lags=(72, 96)),
    S("比例 40%（机制电价 0.360）", "机制参数", plant="C", ratio=0.4),
    S("比例 100%（机制电价 0.360）", "机制参数", plant="C", ratio=1.0),
    S("机制电价 0.20（比例 80%）", "机制参数", plant="C", strike=200.0),
    S("机制电价 0.30（比例 80%）", "机制参数", plant="C", strike=300.0),
    S("机制电价 0.40（比例 80%）", "机制参数", plant="C", strike=400.0),
    S("定量口径（山东式，0.360，年电量 80%）", "结算口径", mode="fixed"),
    S("B 模型估计参考价（旧口径）", "参考价口径", plant="B", official_ref=False),
    S("C 模型估计参考价（旧口径）", "参考价口径", plant="C", official_ref=False),
    S("A 低价节点（价格×官方/模型参考价比）", "电站节点", node_scale=True),
    S("C 低价节点（价格×官方/模型参考价比）", "电站节点", plant="C", node_scale=True),
]


def run(sc: dict) -> list[dict]:
    bp = dataclasses.replace(BatteryParams(), **sc["bp"])
    ep = dataclasses.replace(EnvParams(), **sc["ep"])
    df, P, V, _, bp, ep = exp.prepare(ROOT, sc["plant"], bp=bp, ep=ep, **sc["prep"])
    lo, hi = (int((df.index < d).sum()) for d in sc["win"])
    d = df.iloc[lo:hi]
    yrs = len(d) / 8760
    res = exp.eval_baselines(df, P, V, lo, hi, bp, ep)
    res.pop("规则", None)
    extra = {}
    if sc["mode"] == "fixed":
        vol = 0.8 * d["pv_mw"].sum() / yrs
        for k, r in res.items():
            c = settlement.monthly_cfd_fixed_volume(d.join(r[["counted_export_mw"]]), 360.0, vol)
            extra[k] = (c["cfd_payment"].sum(), int((c["export_mwh"] < c["mech_volume_mwh"]).sum()))
    rows, base = [], None
    for k, r in res.items():
        sm = baselines.summarize(r, d, bp, ep.dt_hours)
        cfd = sm["cfd"] + (extra[k][0] if extra else 0.0)
        net = sm["net"] + (extra[k][0] if extra else 0.0)
        if base is None:
            base = net
        b = base
        if k == "完美预见" and "nb_net" in r:      # like-for-like benchmark: no-battery plant with the same information
            b = float(r["nb_net"].sum())
            if extra:                                # volume-based CfD: the benchmark plant's own fixed-volume payment
                cb = settlement.monthly_cfd_fixed_volume(d.join(r[["nb_counted_export_mw"]].rename(columns={"nb_counted_export_mw": "counted_export_mw"})), 360.0, vol)
                b += float(cb["cfd_payment"].sum())
        rows.append(dict(group=sc["group"], scenario=sc["name"], window=f"{sc['win'][0]}..{sc['win'][1]}",
                         plant=sc["plant"], strategy=k, net=net / yrs, cfd=cfd / yrs, deg=sm["deg_cost"] / yrs,
                         bess_gain=(net - b) / yrs, bess_gross=(net - b + sm["deg_cost"]) / yrs,
                         eq_cycles=sm["eq_cycles"] / yrs, curtail_pct=sm["curtail_pct"],
                         neg_export_pct=sm["neg_export_pct"], power_mw=bp.power_mw, energy_mwh=bp.energy_mwh,
                         months_below_volume=extra[k][1] if extra else np.nan))
    pf = rows[-1]["bess_gain"]
    for r in rows:
        r["pct_of_pf"] = 100 * r["bess_gain"] / max(pf, 1e-9)
    return rows


def investment(t: pd.DataFrame, capex_kwh=800.0, rate=0.06, opex=0.015, cycle_life=6000,
               calendar=15, capacity_price=200.0) -> pd.DataFrame:
    """配储投资指标。年现金流用"毛增收"（未扣退化成本），电池寿命由循环次数和日历寿命共同决定，
    避免把退化成本和初始投资重复计算。capacity_price 为独立储能容量电价（元/kW·年），仅作对照。"""
    rows = []
    for _, r in t[t.strategy != "无储能"].iterrows():
        life = int(max(1, min(calendar, np.floor(cycle_life / max(r.eq_cycles, 1e-9)))))
        capex = r.energy_mwh * 1000 * capex_kwh
        ann = sum((1 + rate) ** -k for k in range(1, life + 1))
        cf = economics.project_cashflow(capex, r.bess_gross, opex * capex, life)
        cap_rev = capacity_price * r.power_mw * 1000
        cf2 = economics.project_cashflow(capex, r.bess_gross + cap_rev, opex * capex, life)
        rows.append(dict(group=r.group, scenario=r.scenario, strategy=r.strategy, gross_wan=r.bess_gross / 1e4,
                         cycles=r.eq_cycles, life_yr=life, payback_yr=capex / max(r.bess_gross - opex * capex, 1e-9),
                         npv_wan=economics.npv(rate, cf) / 1e4, irr_pct=100 * economics.irr(cf),
                         breakeven_capex_kwh=r.bess_gross * ann / (1 + opex * ann) / (r.energy_mwh * 1000),
                         irr_with_capacity_pct=100 * economics.irr(cf2),
                         npv_with_capacity_wan=economics.npv(rate, cf2) / 1e4))
    return pd.DataFrame(rows)


MAIN = ("2026-01-01", "2026-09-17")      # 主样本：发电侧全省节点参考价


def main_sample_scenarios():
    """把情景改到主样本。去掉不适用的：价格口径组（主样本本身即发电侧价）、测试期、
    信息时点组（主样本无实时偏差预测）、除湛江外的城市（主样本天气只下载了湛江/广州）。"""
    out = []
    for sc in SCENARIOS:
        if sc["group"] in ("价格口径", "信息时点", "电站位置") or "测试期" in sc["name"]:
            continue
        out.append(dict(sc, win=MAIN, prep={**sc["prep"], "price_source": "ext"}))
    return out


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    sample = sys.argv[3] if len(sys.argv) > 3 else "usp"
    todo = main_sample_scenarios() if sample == "ext" else SCENARIOS
    with Pool(n) as pool:
        out = pool.map(run, todo, chunksize=1)
    t = pd.DataFrame([r for rows in out for r in rows])
    res_dir = pathlib.Path(ROOT) / "results"
    res_dir.mkdir(exist_ok=True)
    tag = "_ext" if sample == "ext" else ""
    t.to_csv(res_dir / f"robustness{tag}.csv", index=False, encoding="utf-8-sig")
    inv = investment(t)
    inv.to_csv(res_dir / f"investment{tag}_robust.csv" if tag else res_dir / "investment.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    s = t.copy()
    for c in ("net", "cfd", "bess_gain", "bess_gross"):
        s[c] = (s[c] / 1e4).round(0)
    print(s[["group", "scenario", "strategy", "net", "cfd", "bess_gain", "bess_gross", "pct_of_pf", "eq_cycles",
             "curtail_pct", "neg_export_pct", "months_below_volume"]].round(1).to_string(index=False))
    print(inv.round(1).to_string(index=False))
