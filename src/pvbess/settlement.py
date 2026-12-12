"""新能源可持续发展价格结算机制（136 号文）的月度差价结算。

两种电量口径：

1. 比例口径（广东，粤发改价格〔2025〕263 号）：
     机制电量 = 当月实际上网电量 × 机制电量比例
     差价收入 = 机制电量 × (机制电价 − 当月发电侧实时市场同类型电源加权均价)
   于是每多上网 1 MWh，就多得 比例 × (机制电价 − 参考价)，本模块称之为"溢价"。
   溢价在一个月内是常数，与电站自己的成交价无关。

2. 定量口径（136 号文原文、山东等）：
     年度机制电量分解到月，结算电量 = min(实际上网电量, 当月分解电量)

参考价权重：用全省同类型电源出力（ref_weight_col）加权。没有全省数据时只能用
本站出力近似，需在论文中说明。
"""
import numpy as np
import pandas as pd


def monthly_ref_price(df: pd.DataFrame, ref_weight_col: str = "ref_weight") -> pd.Series:
    g = df.groupby(df.index.to_period("M"))
    return g.apply(lambda x: (x["price"] * x[ref_weight_col]).sum()
                   / max(x[ref_weight_col].sum(), 1e-9)).rename("ref_price")


def add_premium(df: pd.DataFrame, strike: float, ratio: float,
                ref_weight_col: str = "ref_weight", ref_override: pd.Series | None = None) -> pd.DataFrame:
    """比例口径下，给每个时刻加上两列：

    premium       当月真实溢价 = ratio × (strike − 当月参考价)，月末才知道
    premium_fcst  决策时可用的估计 = 上一个月的真实溢价（第一个月用当月值，属轻微信息泄漏）
    ratio = 0 表示不纳入机制（例如广东新建集中式光伏）。
    """
    out = df.copy()
    if ratio <= 0:
        out["premium"] = 0.0
        out["premium_fcst"] = 0.0
        return out
    ref = monthly_ref_price(out, ref_weight_col)
    if ref_override is not None:          # 用交易中心公布的官方月度参考价覆盖模型估计值（按月对齐，缺的月份保留估计值）
        ref = ref_override.reindex(ref.index).fillna(ref)
    prem = ratio * (strike - ref)
    prev = prem.shift(1).fillna(prem.iloc[0])
    per = out.index.to_period("M")
    out["premium"] = prem.reindex(per).to_numpy()
    out["premium_fcst"] = prev.reindex(per).to_numpy()
    return out


def monthly_cfd_proportional(df: pd.DataFrame, strike: float, ratio: float,
                             dt_hours: float = 1.0, ref_weight_col: str = "ref_weight",
                             counted_col: str = "counted_export_mw") -> pd.DataFrame:
    """广东口径。df 需有 DatetimeIndex 及列 price、counted_col、ref_weight_col。"""
    g = df.groupby(df.index.to_period("M"))
    out = pd.DataFrame({"ref_price": monthly_ref_price(df, ref_weight_col),
                        "export_mwh": g[counted_col].sum() * dt_hours})
    out["mech_mwh"] = ratio * out["export_mwh"]
    out["cfd_payment"] = out["mech_mwh"] * (strike - out["ref_price"])
    return out


def monthly_cfd_fixed_volume(df: pd.DataFrame, strike: float, mech_volume_mwh_year: float,
                             dt_hours: float = 1.0, ref_weight_col: str = "ref_weight",
                             counted_col: str = "counted_export_mw") -> pd.DataFrame:
    """定量口径。年度机制电量按各月参考权重占比分解到月。"""
    g = df.groupby(df.index.to_period("M"))
    w = g[ref_weight_col].sum()
    years = max(len(w) / 12.0, 1e-9)
    vol = mech_volume_mwh_year * years * w / max(w.sum(), 1e-9)
    actual = g[counted_col].sum() * dt_hours
    out = pd.DataFrame({"ref_price": monthly_ref_price(df, ref_weight_col),
                        "mech_volume_mwh": vol, "export_mwh": actual})
    out["mech_mwh"] = np.minimum(actual, vol)
    out["cfd_payment"] = out["mech_mwh"] * (strike - out["ref_price"])
    return out
