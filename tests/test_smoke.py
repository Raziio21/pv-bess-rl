import numpy as np

from pvbess import BatteryParams, EnvParams, PVBessEnv, baselines, economics, settlement, synthetic


def _data(days=30, strike=360.0, ratio=0.8):
    df = synthetic.make(days=days)
    df["ref_weight"] = df["pv_mw"]
    return settlement.add_premium(df, strike, ratio)


def test_env_runs():
    env = PVBessEnv(_data(), BatteryParams(), EnvParams())
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert 0.0 <= info["soc"] <= 1.0
        assert info["export_mw"] <= EnvParams().grid_limit_mw + 1e-6
        total += r
        done = term or trunc
    assert np.isfinite(total)


def test_baseline_ordering():
    df = _data(days=20)
    bp, ep = BatteryParams(), EnvParams()
    net = {name: baselines.summarize(fn(df, bp, ep), df, bp, ep.dt_hours)["net"]
           for name, fn in [("none", baselines.no_battery), ("rule", baselines.rule_based),
                            ("mpc", baselines.mpc), ("pf", baselines.perfect_foresight)]}
    assert net["pf"] >= max(net["none"], net["rule"], net["mpc"]) - 1e-6
    assert net["mpc"] >= net["rule"] - 1e-6      # 合成数据上 MPC 不应输给朴素规则


def test_energy_balance():
    df = _data(days=10)
    bp, ep = BatteryParams(), EnvParams()
    for fn in (baselines.rule_based, baselines.mpc, baselines.perfect_foresight):
        res = fn(df, bp, ep)
        assert res["export_mw"].min() >= -1e-6
        lhs = res["export_mw"] + res["curtail_mw"] - res["p_bat_mw"]
        assert np.allclose(lhs, df["pv_mw"], atol=1e-5)


def test_premium_matches_monthly_settlement():
    """逐时计提的溢价收入应与月度差价结算一致（比例口径）。"""
    df = _data(days=60)
    bp, ep = BatteryParams(), EnvParams()
    res = baselines.rule_based(df, bp, ep)
    cfd = settlement.monthly_cfd_proportional(df.join(res[["counted_export_mw"]]), 360.0, 0.8)
    assert abs(cfd["cfd_payment"].sum() - res["cfd_accrual"].sum()) < 1e-3 * max(1.0, abs(cfd["cfd_payment"].sum()))


def test_no_mechanism_and_economics():
    df = settlement.add_premium(synthetic.make(days=10).assign(ref_weight=1.0), 360.0, 0.0)
    assert (df["premium"] == 0).all()
    cf = economics.project_cashflow(1000.0, 200.0, 20.0, 10)
    assert abs(economics.npv(economics.irr(cf), cf)) < 1e-6
    assert 5 < economics.payback_years(cf) < 6
