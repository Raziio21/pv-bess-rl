"""光储电站现货市场环境（价格接受者，按实时价结算）。

每步智能体给出电池功率指令 a ∈ [-1, 1]（乘以额定功率）。
并网电量 = 光伏 + 电池功率，受并网容量限制，多余光伏被弃。
奖励 = 现货收入 + 机制差价收入（比例口径下按"溢价"逐时计提）− 退化成本。

负电价时光伏有三种去向：弃光、继续上网、给电池充电。
是否上网由 sell_pv 决定，默认规则是"预测价 + 预测溢价 ≥ 0 就上网"：
纳入机制的电站在负电价时仍可能选择上网，因为每度上网电量还能拿到溢价。
"""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd

from .battery import Battery, BatteryParams


@dataclass
class EnvParams:
    dt_hours: float = 1.0
    grid_limit_mw: float = 100.0
    allow_grid_charging: bool = False
    bess_export_counts: float = 1.0   # k：储能放电计入机制电量的比例（1=并网点净上网，0=只计光伏直接上网，1/η≈1.108=按光伏逆变器侧发电量计）
    episode_hours: int = 168
    lookahead_hours: int = 24
    reward_scale: float = 1e-4
    price_norm: float = 500.0


def dispatch_step(pv, price, premium, p_cmd, sell_pv, bat: Battery, ep: EnvParams):
    """单步物理与结算。所有策略与环境共用，保证口径一致。

    premium：当月真实溢价（元/MWh），用于记账；决策只应依据预测值。
    sell_pv：本时段光伏是否上网；False 时未被电池吸收的光伏全部弃掉。
    """
    dt = ep.dt_hours
    if p_cmd < 0 and not ep.allow_grid_charging:
        p_cmd = -min(-p_cmd, pv)          # 只能用光伏充电（含本应弃掉的部分）
    if p_cmd > 0:                         # 光伏优先占用并网容量，放电只用剩余容量
        pv_out = min(pv, ep.grid_limit_mw) if sell_pv else 0.0
        p_cmd = min(p_cmd, max(ep.grid_limit_mw - pv_out, 0.0))
    p_bat, deg = bat.step(p_cmd, dt)
    charge, discharge = max(-p_bat, 0.0), max(p_bat, 0.0)
    pv_to_bat = min(charge, pv)
    grid_to_bat = charge - pv_to_bat
    pv_left = pv - pv_to_bat
    pv_export = min(pv_left, ep.grid_limit_mw - discharge + grid_to_bat) if sell_pv else 0.0
    pv_export = max(pv_export, 0.0)
    export = pv_export + discharge - grid_to_bat
    counted = pv_export + float(ep.bess_export_counts) * (export - pv_export)   # k 可取 0–1/η 之间的小数
    return {"export_mw": export, "pv_export_mw": pv_export, "counted_export_mw": counted,
            "p_bat_mw": p_bat, "curtail_mw": pv_left - pv_export,
            "revenue": export * price * dt, "cfd_accrual": counted * premium * dt,
            "deg_cost": deg, "soc": bat.soc,
            "neg_price_export_mwh": pv_export * dt if price < 0 else 0.0}


def default_sell_rule(price_fcst: float, premium_fcst: float) -> bool:
    return (price_fcst + premium_fcst) >= 0.0


class PVBessEnv(gym.Env):
    """观测：电量、时刻、当前日前价与出力、预测溢价、当前价在未来窗口中的分位，
    以及未来 lookahead 小时的价格预测和光伏预测（均为决策时可见的信息）。
    奖励：相对"同一上网规则下无储能"的增量净收入，便于学习。
    """
    metadata = {"render_modes": []}

    def __init__(self, data: pd.DataFrame, bat: BatteryParams | None = None,
                 params: EnvParams | None = None, random_start: bool = True,
                 t_range: tuple[int, int] | None = None, da_publish_hour: int = 18,
                 extra_features: bool = False, ref_action=None, ref_soc=None,
                 residual_scale: float = 1.0):
        """extra_features：观测中加入全省净负荷/风电/新能源预测和昨日价差偏离。
        ref_action、ref_soc：参考策略（MPC）在同一数据上的动作（归一化到 [-1,1]）和电量轨迹。
        给出后进入残差模式：实际动作 = clip(ref_action + residual_scale × 智能体动作)。
        """
        from .data import build_lookahead
        for col in ("price", "price_fcst", "pv_mw"):
            if col not in data.columns:
                raise ValueError(f"data 缺少列 {col}")
        d = data.copy()
        for col in ("premium", "premium_fcst"):
            if col not in d.columns:
                d[col] = 0.0
        if "price_da" not in d.columns:
            d["price_da"] = d["price_fcst"]
        self.ep = params or EnvParams()
        self.bat = Battery(bat or BatteryParams())
        self.random_start = random_start
        self.look = int(round(self.ep.lookahead_hours / self.ep.dt_hours))
        self.extra = bool(extra_features)
        if self.extra:
            self.P, self.V, ex = build_lookahead(d, self.look, da_publish_hour, ("netload_fcst",))
            self.NL = ex["netload_fcst"]
            self.nl = d["netload_fcst"].to_numpy(float)
            self.wind = d["wind_fcst"].to_numpy(float)
            self.ne = d["newenergy_fcst"].to_numpy(float)
            self.dev1 = d["dev_lag24"].to_numpy(float)
            self.dev2 = d["dev_yday_mean"].to_numpy(float)
        else:
            self.P, self.V = build_lookahead(d, self.look, da_publish_hour)
        self.ref_a = None if ref_action is None else np.asarray(ref_action, float)
        self.ref_soc = None if ref_soc is None else np.asarray(ref_soc, float)
        self.res_scale = residual_scale
        self.index = d.index
        self.price = d["price"].to_numpy(float)
        self.pf = d["price_fcst"].to_numpy(float)
        self.pv = d["pv_mw"].to_numpy(float)
        self.prem = d["premium"].to_numpy(float)
        self.premf = d["premium_fcst"].to_numpy(float)
        hour = d.index.hour.to_numpy() if isinstance(d.index, pd.DatetimeIndex) else np.arange(len(d)) % 24
        self.hs, self.hc = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        self.sell = (self.pf + self.premf) >= 0.0
        self.base = np.where(self.sell, np.minimum(self.pv, self.ep.grid_limit_mw), 0.0) \
            * (self.price + self.prem) * self.ep.dt_hours
        self.lo, self.hi = t_range or (0, len(d))
        self.steps = min(int(round(self.ep.episode_hours / self.ep.dt_hours)), self.hi - self.lo)
        self.pv_norm = float(max(self.pv.max(), 1e-6))
        n_obs = 9 + 2 * self.look + (5 + self.look if self.extra else 0) + (2 if self.ref_a is not None else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.t0 = self.t = self.lo

    def _obs(self) -> np.ndarray:
        t = min(self.t, len(self.price) - 1)
        pn = self.ep.price_norm
        win = self.P[t]
        rank = float((win < self.pf[t]).mean())
        # 价格用窗口均值做相对化：策略看到的是"相对今天贵还是便宜"，对价格水平漂移更稳健
        level = max(float(np.mean(np.abs(win))), 50.0)
        parts = [
            [self.bat.soc, self.hs[t], self.hc[t], self.pf[t] / level - 1.0, self.pv[t] / self.pv_norm,
             self.premf[t] / pn, rank, level / pn, (win.max() - win.min()) / level],
            win / level - 1.0, self.V[t] / self.pv_norm,
        ]
        if self.extra:
            nl_level = max(float(self.NL[t].mean()), 1.0)
            parts += [[self.nl[t] / 1e5, self.wind[t] / 1.5e4, self.ne[t] / 2e4,
                       self.dev1[t] / level, self.dev2[t] / level],
                      self.NL[t] / nl_level - 1.0]
        if self.ref_a is not None:
            parts.append([self.ref_a[t], self.bat.soc - self.ref_soc[t]])
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        hi = self.hi - self.steps
        self.t0 = int(self.np_random.integers(self.lo, hi + 1)) if self.random_start else self.lo
        if options and "start" in options:
            self.t0 = int(options["start"])
        self.t = self.t0
        self.bat.reset(float(self.np_random.uniform(self.bat.p.soc_min, self.bat.p.soc_max))
                       if self.random_start else None)
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        t = self.t
        if self.ref_a is not None:
            a = float(np.clip(self.ref_a[t] + self.res_scale * a, -1.0, 1.0))
        info = dispatch_step(self.pv[t], self.price[t], self.prem[t], a * self.bat.p.power_mw,
                             bool(self.sell[t]), self.bat, self.ep)
        reward = (info["revenue"] + info["cfd_accrual"] - info["deg_cost"] - self.base[t]) \
            * self.ep.reward_scale
        self.t += 1
        truncated = (self.t - self.t0) >= self.steps
        return self._obs(), reward, False, truncated, info

    def evaluate(self, policy) -> pd.DataFrame:
        """在 [lo, hi) 上从头到尾跑一遍确定性策略。policy(obs) -> 动作。"""
        self.t0 = self.t = self.lo
        self.bat.reset()
        steps, self.steps = self.steps, self.hi - self.lo
        rows, obs = [], self._obs()
        for _ in range(self.steps):
            obs, _, _, _, info = self.step(policy(obs))
            rows.append(info)
        self.steps = steps
        return pd.DataFrame(rows, index=self.index[self.lo:self.hi])
