"""实验公共部分：装载广东数据、划分训练/测试、评估基线。"""
import pandas as pd

from pvbess import BatteryParams, EnvParams, baselines, data, forecast, settlement

PLANTS = {
    "A": dict(strike=0.0, ratio=0.0),      # 新建集中式光伏：不纳入机制
    "B": dict(strike=453.0, ratio=0.5),    # 存量集中式（2025 年起并网，110 kV 及以上）
    "C": dict(strike=360.0, ratio=0.8),    # 新建分布式（110 kV 以下）
}
TEST_START = "2026-02-01"                  # 训练：2025-01-01 至 2026-01-31；测试：2026-02-01 至 2026-04-30
CAPEX_BESS = 40.0 * 1000 * 800             # 40 MWh × 800 元/kWh


def prepare(root, plant: str = "A", city: str = "zhanjiang", price_source: str = "usp",
            strike=None, ratio=None, lags=(24, 48), da_publish_hour: int = 18, bp=None, ep=None,
            official_ref: bool = True, node_scale: bool = False):
    """official_ref：B、C 类用交易中心公布的月度光伏参考价（默认）。
    node_scale：把电站结算价（日前、实时）按月乘以"官方参考价 ÷ 模型参考价"，
    模拟电站位于光伏密集、价格偏低的节点（敏感性情景）。"""
    ext = price_source == "ext"
    df = data.load_gd_ext(root, city) if ext else data.load_gd(root, city, price_source=price_source)
    off = _official()
    if node_scale:
        mref = settlement.monthly_ref_price(df)
        k = (off.reindex(mref.index) / mref).fillna(1.0)
        f = k.reindex(df.index.to_period("M")).to_numpy()
        for c in ("price", "price_da"):
            df[c] = df[c] * f
        dev = df["price"] - df["price_da"]
        df["dev_lag24"] = dev.shift(24).fillna(0.0)
        df["dev_yday_mean"] = dev.groupby(df.index.normalize()).transform("mean").shift(24).fillna(0.0)
        df["price_fcst"] = df["price_da"]
    pl = dict(PLANTS[plant])
    if strike is not None:
        pl["strike"] = strike
    if ratio is not None:
        pl["ratio"] = ratio
    if official_ref and pl["ratio"] > 0:
        pl["ref_override"] = off
    df = settlement.add_premium(df, **pl)
    if ext:   # 延长样本没有边界预测，不做实时偏差预测（MPC+预测 退化为 MPC）
        df["dev_pred_d0"] = 0.0
        df["dev_pred_d1"] = 0.0
    else:
        df = forecast.add_dev_forecast(df, lags=lags)
    df["price_now_corr"] = df["price_da"] + df["dev_pred_d0"]
    ep, bp = ep or EnvParams(), bp or BatteryParams()
    P, V = data.build_lookahead(df, int(ep.lookahead_hours), da_publish_hour)
    _PC[id(df)] = data.build_lookahead(df, int(ep.lookahead_hours), da_publish_hour, corrected=True)[0]
    split = int((df.index < TEST_START).sum())
    return df, P, V, split, bp, ep


_PC = {}


def _official() -> pd.Series:
    import pathlib
    o = pd.read_csv(pathlib.Path(__file__).parents[1] / "data/collected/gd_official_ref_price.csv")
    return pd.Series(o["pv"].values, index=pd.PeriodIndex(o["month"], freq="M"))


def corrected_lookahead(df):
    """修正后的价格前瞻矩阵（日前价 + 滚动偏差预测），按 df 缓存。"""
    key = id(df)
    if key not in _PC:
        _PC[key] = data.build_lookahead(df, 24, corrected=True)[0]
    return _PC[key]


def eval_baselines(df, P, V, lo, hi, bp, ep) -> dict:
    d = df.iloc[lo:hi]
    out = {
        "无储能": baselines.no_battery(d, bp, ep),
        "规则": baselines.rule_based(d, bp, ep),
        "MPC": baselines.mpc(d, bp, ep, P[lo:hi], V[lo:hi]),
        "MPC+预测": baselines.mpc(d, bp, ep, corrected_lookahead(df)[lo:hi], V[lo:hi], now_col="price_now_corr"),
        "完美预见": baselines.perfect_foresight(d, bp, ep),
    }
    return out


def table(results: dict, d: pd.DataFrame, bp, ep) -> pd.DataFrame:
    yrs = len(d) / 8760
    rows = []
    for name, res in results.items():
        sm = baselines.summarize(res, d, bp, ep.dt_hours)
        rows.append({"strategy": name, "net": sm["net"] / yrs, "spot": sm["spot_revenue"] / yrs,
                     "cfd": sm["cfd"] / yrs, "deg": sm["deg_cost"] / yrs,
                     "eq_cycles": sm["eq_cycles"] / yrs, "curtail_pct": sm["curtail_pct"],
                     "neg_export_pct": sm["neg_export_pct"]})
    t = pd.DataFrame(rows).set_index("strategy")
    t["bess_gain"] = t["net"] - t.loc["无储能", "net"]
    if "完美预见" in results and "nb_net" in results["完美预见"]:      # like-for-like: same curtailment information
        t.loc["完美预见", "bess_gain"] = baselines.pf_gain(results["完美预见"]) / yrs
    t["pct_of_pf"] = 100 * t["bess_gain"] / max(t.loc["完美预见", "bess_gain"], 1e-9)
    return t


def show(t: pd.DataFrame, title: str) -> None:
    s = t.copy()
    for c in ("net", "spot", "cfd", "deg", "bess_gain"):
        s[c] = (s[c] / 1e4).round(0)
    print(f"\n[{title}]  金额：万元/年")
    print(s.round(1).to_string())
