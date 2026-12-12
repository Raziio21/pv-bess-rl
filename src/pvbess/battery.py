"""电池模型。功率以交流侧计：放电为正，充电为负。"""
from dataclasses import dataclass


@dataclass
class BatteryParams:
    power_mw: float = 20.0
    energy_mwh: float = 40.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    deg_cost_per_mwh: float = 60.0  # 每 MWh 交流侧吞吐的退化成本


class Battery:
    def __init__(self, p: BatteryParams):
        self.p = p
        self.soc = p.soc_init

    def reset(self, soc: float | None = None) -> None:
        self.soc = self.p.soc_init if soc is None else soc

    def max_discharge_mw(self, dt: float) -> float:
        e = (self.soc - self.p.soc_min) * self.p.energy_mwh * self.p.eta_discharge
        return max(0.0, min(self.p.power_mw, e / dt))

    def max_charge_mw(self, dt: float) -> float:
        e = (self.p.soc_max - self.soc) * self.p.energy_mwh / self.p.eta_charge
        return max(0.0, min(self.p.power_mw, e / dt))

    def step(self, p_cmd_mw: float, dt: float) -> tuple[float, float]:
        """执行功率指令，返回 (实际功率 MW, 退化成本)。"""
        if p_cmd_mw >= 0:
            p = min(p_cmd_mw, self.max_discharge_mw(dt))
            self.soc -= p * dt / self.p.eta_discharge / self.p.energy_mwh
        else:
            p = -min(-p_cmd_mw, self.max_charge_mw(dt))
            self.soc += -p * dt * self.p.eta_charge / self.p.energy_mwh
        self.soc = min(max(self.soc, self.p.soc_min), self.p.soc_max)
        return p, abs(p) * dt * self.p.deg_cost_per_mwh
