"""实时价相对日前价的偏差预测（岭回归，按月滚动重训）。

目的：给 MPC 一个比"直接用日前价"更好的实时价预测，即"先预测、再优化"。

两个模型，区别只在可用的滞后信息：
  d0  预测"今天"各小时的偏差：可用昨天同时段的偏差、昨天全天平均偏差
  d1  预测"明天"各小时的偏差：今天还没过完，只能用昨天的（相对目标滞后 48 小时）
其余特征都是日前已发布的：全省净负荷、风电、新能源、光伏预测，日前价及其平方，小时哑变量。

滚动方式：每个月用该月之前的全部数据拟合，预测该月。数据不足 min_months 个月时预测为 0。
假设：实时价在次日可见。这一条需要对照交易中心的实际发布时间核实。
"""
import numpy as np
import pandas as pd


def _features(df: pd.DataFrame, lag_hours: int) -> np.ndarray:
    dev = (df["price"] - df["price_da"])
    daily = dev.groupby(df.index.normalize()).transform("mean")
    X = pd.DataFrame({
        "nl": df["netload_fcst"] / 1e5, "wind": df["wind_fcst"] / 1.5e4,
        "ne": df["newenergy_fcst"] / 2e4, "pvp": df["ref_weight"] / 1.2e4,
        "da": df["price_da"] / 500.0,
        "dev_lag": dev.shift(lag_hours).fillna(0.0) / 100.0,
        "dev_day": daily.shift(lag_hours).fillna(0.0) / 100.0,
    }, index=df.index)
    X["da2"], X["nl2"] = X["da"] ** 2, X["nl"] ** 2
    H = pd.get_dummies(df.index.hour).to_numpy(float)
    return np.hstack([X.to_numpy(float), H])


def add_dev_forecast(df: pd.DataFrame, min_months: int = 3, lam: float = 1.0,
                     clip: float = 150.0, lags=(24, 48)) -> pd.DataFrame:
    """加两列 dev_pred_d0、dev_pred_d1（元/MWh）。预测值截断到 ±clip，避免极端外推。"""
    out = df.copy()
    y = (df["price"] - df["price_da"]).to_numpy(float)
    per = df.index.to_period("M")
    months = per.unique()
    idx = np.arange(len(df))
    for name, lag in (("dev_pred_d0", lags[0]), ("dev_pred_d1", lags[1])):
        X = _features(df, lag)
        pred = np.zeros(len(df))
        for i, m in enumerate(months):
            if i < min_months:
                continue
            te = (per == m)
            tr = idx < idx[te][0]
            A = X[tr]
            mu, sd = A.mean(0), A.std(0) + 1e-9
            A = (A - mu) / sd
            w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
            pred[te] = ((X[te] - mu) / sd) @ w + y[tr].mean()
        out[name] = np.clip(pred, -clip, clip)
    return out
