"""合成数据，仅用于测试代码，不得用于论文结果。"""
import numpy as np
import pandas as pd


def make(days: int = 60, pv_mw: float = 100.0, seed: int = 0, start: str = "2025-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h")
    h = idx.hour.to_numpy()
    clear = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None)
    cloud = np.repeat(rng.uniform(0.3, 1.0, days), 24)
    pv = pv_mw * clear * cloud
    base = 350 + 150 * np.exp(-((h - 19) ** 2) / 8) + 60 * np.exp(-((h - 8) ** 2) / 6)
    price = base - 3.0 * pv + rng.normal(0, 40, len(idx))   # 光伏越多价格越低
    price = np.clip(price, -100, 1500)
    df = pd.DataFrame({"price": price, "pv_mw": pv}, index=idx)
    df["price_fcst"] = df["price"].shift(24).bfill()
    df["price_da"] = df["price_fcst"]
    return df
