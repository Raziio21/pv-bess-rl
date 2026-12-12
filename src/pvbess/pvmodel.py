"""由逐时水平总辐照、气温、风速生成电站交流出力（pvlib，PVWatts 模型）。

输入的辐照是"前一小时平均值"（Open-Meteo 约定），太阳位置取时段中点。
固定倾角、正南朝向；Erbs 分解；Faiman 组件温度；直流/交流容配比 1.2。
这是工程近似模型，没有用实测出力校准。
"""
import numpy as np
import pandas as pd
import pvlib


def ac_power_mw(times_local: pd.DatetimeIndex, ghi, temp_c, wind_ms, lat: float, lon: float,
                ac_mw: float = 100.0, dc_ac_ratio: float = 1.2, tilt: float | None = None,
                azimuth: float = 180.0, gamma_pdc: float = -0.0035, system_loss: float = 0.14,
                tz: str = "Asia/Shanghai") -> np.ndarray:
    tilt = abs(lat) * 0.9 if tilt is None else tilt
    idx = times_local.tz_localize(tz) if times_local.tz is None else times_local
    mid = idx - pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon)
    ghi = pd.Series(np.clip(np.asarray(ghi, float), 0, None), index=mid)
    erbs = pvlib.irradiance.erbs(ghi, sp["zenith"], mid)
    dni_extra = pvlib.irradiance.get_extra_radiation(mid)
    poa = pvlib.irradiance.get_total_irradiance(
        tilt, azimuth, sp["apparent_zenith"], sp["azimuth"],
        erbs["dni"].fillna(0), ghi, erbs["dhi"].fillna(0),
        dni_extra=dni_extra, model="haydavies")["poa_global"].fillna(0).clip(lower=0)
    t_cell = pvlib.temperature.faiman(poa, pd.Series(np.asarray(temp_c, float), index=mid),
                                      pd.Series(np.asarray(wind_ms, float), index=mid))
    pdc0 = ac_mw * dc_ac_ratio
    pdc = pvlib.pvsystem.pvwatts_dc(poa, t_cell, pdc0, gamma_pdc) * (1 - system_loss)
    return np.clip(pdc.to_numpy(), 0, ac_mw)
