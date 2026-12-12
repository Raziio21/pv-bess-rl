"""广东 GD-Spot 数据装载，以及"决策时可见信息"的构造。

列：
  price       实时统一结算点价（用户侧 USP，作发电侧节点价的代理；二者相关系数 0.997）
  price_da    日前统一结算点价
  pv_mw       电站实际出力：ERA5 再分析辐照 → pvlib
  pv_fcst     电站预测出力：ICON 全球模式 d2 预报（提前约 2 天，申报时已可得）→ pvlib
  ref_weight  全省光伏日前预测出力，用作"同类型电源加权均价"的权重

信息可得性假设（写论文时要说明）：
  - 次日的日前价在当日 da_publish_hour（默认 18 点）之后可见；之前用当日同时段日前价代替
  - 光伏预测在整个前瞻窗口内可见
"""
import os
import pathlib

import numpy as np
import pandas as pd

CITIES = {"zhanjiang": (21.2707, 110.3594), "shantou": (23.354, 116.6822),
          "guangzhou": (23.1291, 113.2644), "shenzhen": (22.5431, 114.0579)}


PV_LABEL_SHIFT = int(os.environ.get("PVBESS_PV_SHIFT", "-1"))


def _align(x) -> np.ndarray:
    """Open-Meteo labels radiation by the END of the hour it is averaged over, while the market tables label an
    hour by its START (the province PV forecast and the midday price trough both sit at label 12:00, and the
    simulated output computed from hour-ending weather peaks at label 13:00). Output computed for weather label
    T+1 is therefore the output of market hour T. PVBESS_PV_SHIFT=0 reproduces the unaligned series."""
    x = np.asarray(x, float)
    if PV_LABEL_SHIFT == 0:
        return x
    y = np.roll(x, PV_LABEL_SHIFT)
    if PV_LABEL_SHIFT < 0:
        y[PV_LABEL_SHIFT:] = 0.0
    else:
        y[:PV_LABEL_SHIFT] = 0.0
    return y


def _idx(d: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.to_datetime(d["date"] + " " + d["hour_hhmm"])


def load_gd(root, city: str = "zhanjiang", ac_mw: float = 100.0, price_source: str = "usp") -> pd.DataFrame:
    """price_source: usp（用户侧统一结算点价，全时段）| nodal（发电侧全省节点价；实时节点价仅 2026 年起有，之前用 usp 补）"""
    from .pvmodel import ac_power_mw
    g = pathlib.Path(root) / "data/raw/gd_spot/gd_spot_dataset"
    s = pd.read_csv(g / "data/market/legacy_settlement.csv")
    s.index = _idx(s)
    f = pd.read_csv(g / "data/market/boundary_forecast_d1.csv")
    f.index = _idx(f)
    e = pd.read_csv(g / "analysis_support/era5_reference/era5_reference_4city.csv")
    e = e[e["city"] == city]
    e.index = _idx(e)
    w = pd.read_csv(g / "data/weather/weather_21city_d2_forecast.csv",
                    usecols=["date", "hour_hhmm", "city", "temperature_c",
                             "shortwave_radiation_wm2", "wind_speed_10m_ms"])
    w = w[w["city"] == city]
    w.index = _idx(w)
    lat, lon = CITIES[city]
    rt, da = s["real_time_price"], s["day_ahead_price"]
    if price_source == "nodal":
        nd = pd.read_csv(g / "data/market/nodal_price.csv")
        nd.index = _idx(nd)
        nd = nd.reindex(s.index)
        rt = nd["real_time_nodal_price"].fillna(rt)
        da = nd["day_ahead_nodal_price"].fillna(da)
    df = pd.DataFrame({"price": rt, "price_da": da,
                       "ref_weight": f["pv_forecast_mw"],
                       # 全省日前边界预测（申报前可得），作为 RL 的额外信息
                       "netload_fcst": f["net_load_forecast_mw"], "load_fcst": f["load_forecast_mw"],
                       "wind_fcst": f["wind_forecast_mw"], "newenergy_fcst": f["spot_newenergy_forecast_mw"],
                       }).dropna()
    # 昨日已实现的"实时价 − 日前价"偏差：同一时段的值，以及全天均值。假设实时价在次日可见（滞后 24 小时）
    dev = df["price"] - df["price_da"]
    df["dev_lag24"] = dev.shift(24).fillna(0.0)
    df["dev_yday_mean"] = dev.groupby(df.index.normalize()).transform("mean").shift(24).fillna(0.0)
    df = df.loc[df.index.intersection(e.index).intersection(w.index)].sort_index()
    for name, src in (("pv_mw", e), ("pv_fcst", w)):
        x = src.loc[df.index]
        x = x.interpolate(limit=3).fillna(0.0) if x[["shortwave_radiation_wm2"]].isna().any().any() else x
        df[name] = _align(ac_power_mw(df.index, x["shortwave_radiation_wm2"], x["temperature_c"],
                                      x["wind_speed_10m_ms"], lat, lon, ac_mw=ac_mw))
    ov = os.environ.get("PVBESS_PV_OVERRIDE")
    if ov:   # robustness: replace simulated output by an external profile (CSV: time, pv_mw, pv_fcst)
        o = pd.read_csv(ov, parse_dates=["time"]).set_index("time").reindex(df.index)
        has = o["pv_mw"].notna()
        df.loc[has, "pv_mw"] = o.loc[has, "pv_mw"].clip(0, ac_mw)
        df.loc[has, "pv_fcst"] = o.loc[has, "pv_fcst"].clip(0, ac_mw)
    df["price_fcst"] = df["price_da"]
    return df


def build_lookahead(df: pd.DataFrame, horizon: int = 24, da_publish_hour: int = 18, extra_cols=(),
                    corrected: bool = False):
    """返回未来 1..horizon 小时的预测矩阵（n×horizon，第 0 列是下一小时）：价格 P、光伏 V。

    次日的日前信息在当日 da_publish_hour 之前不可见，用当日同时段的值代替。
    extra_cols 中的列（如全省净负荷预测）按同样的可见性规则处理，放在第三个返回值的字典里。
    序列末尾不足的部分：价格类用最后一天同时段值，光伏为 0。
    """
    n = len(df)
    pvf = df["pv_fcst"].to_numpy(float) if "pv_fcst" in df.columns else df["pv_mw"].to_numpy(float)
    hour = df.index.hour.to_numpy()
    day = (df.index.normalize() - df.index.normalize()[0]).days.to_numpy()
    t = np.arange(n)[:, None]
    k = np.arange(1, horizon + 1)[None, :]
    tgt = np.minimum(t + k, n - 1)
    over = (t + k) > (n - 1)
    hidden = (day[tgt] > day[t]) & (hour[t] < da_publish_hour)
    back = np.maximum(tgt - 24, 0)
    tail = np.maximum(n - 1 - ((horizon - k) % 24), 0)

    def dayahead(col):
        a = df[col].to_numpy(float)
        M = np.where(hidden, a[back], a[tgt])
        return np.where(over, a[tail], M)

    P = dayahead("price_da")
    if corrected:
        # 先预测再优化：日前价 + 偏差预测。次日日前价尚未公布的格子不修正
        d0, d1 = df["dev_pred_d0"].to_numpy(float), df["dev_pred_d1"].to_numpy(float)
        same_day = day[tgt] == day[t]
        corr = np.where(same_day, d0[tgt], np.where(hidden, 0.0, d1[tgt]))
        P = P + np.where(over, 0.0, corr)
    V = np.where(over, 0.0, pvf[tgt])
    if not extra_cols:
        return P, V
    return P, V, {c: dayahead(c) for c in extra_cols}


def load_gd_ext(root, city: str = "zhanjiang", ac_mw: float = 100.0) -> pd.DataFrame:
    """延长样本：全省节点参考价（GD-Spot nodal_price 至 2026-05-31，之后接第三方公开图表 2026-06-01 至 10-25）。

    两者在 2026-05-24 至 05-31 的 192 小时重叠中差值 < 0.005 元/MWh，可视为同一序列。
    实时价 2026 年起才有；2026-09-17 至 10-24 实时缺失，日前 10-20 至 10-24 缺失，均保留为缺失。
    出力：Open-Meteo ERA5（与 GD-Spot 内 ERA5 逐小时一致）；日前预测：Open-Meteo 提前两天的预报。
    边界预测在 2026-05 之后没有，因此该样本不支持"MPC+预测"。
    """
    from .pvmodel import ac_power_mw
    root = pathlib.Path(root)
    g = root / "data/raw/gd_spot/gd_spot_dataset"
    nd = pd.read_csv(g / "data/market/nodal_price.csv")
    nd.index = _idx(nd)
    nd = nd.rename(columns={"day_ahead_nodal_price": "price_da", "real_time_nodal_price": "price"})[["price_da", "price"]]
    h = pd.read_csv(root / "data/raw/haolang/gd_province_hourly_20260524_20261025.csv")
    h.index = pd.to_datetime(h["date"] + " " + h["source_hour_label"])
    h = h.rename(columns={"day_ahead_CNY_per_MWh": "price_da", "real_time_CNY_per_MWh": "price"})[["price_da", "price"]]
    px = pd.concat([nd[nd.index < "2026-06-01"], h[h.index >= "2026-06-01"]]).sort_index()
    w = pd.read_csv(root / f"data/raw/openmeteo/{city}.csv", parse_dates=["time"]).set_index("time")
    lat, lon = CITIES[city]
    df = px.join(w, how="inner")
    df["pv_mw"] = _align(ac_power_mw(df.index, df["ghi_era5"].fillna(0), df["temp_era5"].ffill(), df["wind_era5"].ffill(),
                                     lat, lon, ac_mw=ac_mw))
    df["pv_fcst"] = _align(ac_power_mw(df.index, df["ghi_fc_d2"], df["temp_fc_d1"], df["wind_fc_d1"], lat, lon, ac_mw=ac_mw))
    ov = os.environ.get("PVBESS_PV_OVERRIDE")
    if ov:   # 稳健性：用实测出力替换模拟出力（CSV：time, pv_mw, pv_fcst；只替换文件覆盖的时段）
        o = pd.read_csv(ov, parse_dates=["time"]).set_index("time").reindex(df.index)
        has = o["pv_mw"].notna()
        df.loc[has, "pv_mw"] = o.loc[has, "pv_mw"].clip(0, ac_mw)
        df.loc[has, "pv_fcst"] = o.loc[has, "pv_fcst"].clip(0, ac_mw)
    df["ref_weight"] = df["pv_fcst"]
    df["price_fcst"] = df["price_da"]
    dev = df["price"] - df["price_da"]
    df["dev_lag24"] = dev.shift(24).fillna(0.0)
    df["dev_yday_mean"] = dev.groupby(df.index.normalize()).transform("mean").shift(24).fillna(0.0)
    return df.drop(columns=[c for c in w.columns])
