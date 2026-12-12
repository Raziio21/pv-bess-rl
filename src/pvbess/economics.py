"""技术经济指标：NPV、IRR、LCOE、静态回收期。现金流 cf[0] 为第 0 年（通常为负的投资）。"""
import numpy as np
from scipy.optimize import brentq


def npv(rate: float, cf) -> float:
    cf = np.asarray(cf, float)
    return float((cf / (1 + rate) ** np.arange(len(cf))).sum())


def irr(cf) -> float:
    cf = np.asarray(cf, float)
    if not (cf.min() < 0 < cf.max()):
        return float("nan")
    try:
        return float(brentq(lambda r: npv(r, cf), -0.99, 10.0))
    except ValueError:
        return float("nan")


def payback_years(cf) -> float:
    cum = np.cumsum(np.asarray(cf, float))
    idx = np.where(cum >= 0)[0]
    if len(idx) == 0:
        return float("inf")
    k = int(idx[0])
    if k == 0:
        return 0.0
    return float(k - 1 + (-cum[k - 1]) / (cum[k] - cum[k - 1]))


def lcoe(capex: float, opex_year: float, energy_mwh_year: float, rate: float, years: int) -> float:
    disc = (1 + rate) ** -np.arange(1, years + 1)
    return float((capex + opex_year * disc.sum()) / (energy_mwh_year * disc.sum()))


def project_cashflow(capex: float, revenue_year: float, opex_year: float, years: int,
                     revenue_growth: float = 0.0) -> np.ndarray:
    rev = revenue_year * (1 + revenue_growth) ** np.arange(years)
    return np.concatenate([[-capex], rev - opex_year])
