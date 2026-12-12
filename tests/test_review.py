"""Checks added for submission (2 Dec 2026): battery energy accounting, deviation-charge formula against hand values,
no use of future RT prices by MPC, the closed-form break-even cost, and a fixed bootstrap seed."""
import os, pathlib, subprocess, sys, tempfile
import numpy as np, pandas as pd, pytest

from pvbess import BatteryParams, EnvParams, baselines, economics, settlement, synthetic, twosettle

ROOT = pathlib.Path(__file__).parents[1]


def _data(days=10):
    df = synthetic.make(days=days); df["ref_weight"] = df["pv_mw"]
    return settlement.add_premium(df, 360.0, 0.8)


def test_soc_bounds_and_energy_accounting():
    """State of charge stays in its window, and the change in stored energy equals η_c·charge − discharge/η_d."""
    df, bp, ep = _data(), BatteryParams(), EnvParams()
    for fn in (baselines.rule_based, baselines.mpc, baselines.perfect_foresight):
        r = fn(df, bp, ep)
        assert r["soc"].min() >= bp.soc_min - 1e-6 and r["soc"].max() <= bp.soc_max + 1e-6
        p = r["p_bat_mw"].to_numpy() * ep.dt_hours
        stored = (bp.eta_charge * np.clip(-p, 0, None) - np.clip(p, 0, None) / bp.eta_discharge).sum()
        assert abs(stored - (r["soc"].iloc[-1] - bp.soc_init) * bp.energy_mwh) < 1e-4


def test_deviation_charges_match_hand_values():
    """Settlement rules §9.2.2.6–7 at Pcap = 100 MW and Δ = 0.2, one hour per row."""
    idx = pd.date_range("2026-03-01", periods=4, freq="h")
    res = pd.DataFrame({"export_mw": [50, 50, 10, 50], "q_da": [50, 30, 0, 30], "curtail_mw": [0, 0, 0, 5]}, index=idx)
    d = pd.DataFrame({"price": [300, 400, 300, 300], "price_da": [300, -30, 200, 100]}, index=idx)
    c = twosettle.deviation_costs(res, d, 100.0, 0.2)
    # row 2: e = 20/50 = 0.4 → 50·0.2 = 10 MWh; row 3: e = 10/20 = 0.5 → 10·0.3 = 3 MWh; row 4 curtailed, exempt
    assert c["excess_mwh"] == pytest.approx(13.0)
    assert c["penalty_per_beta"] == pytest.approx(10 * 30 + 3 * 200)
    # claw-back: row 2 deviation 20 beyond band 10 → 10 MWh × (400 + 30); row 3 band 0.2·20 = 4 → 6 MWh × 100;
    # row 4 band 10 → 10 MWh × 200; summed within the month and kept only if positive
    assert c["clawback"] == pytest.approx(10 * 430 + 6 * 100 + 10 * 200)
    no_ex = twosettle.deviation_costs(res, d, 100.0, 0.2, exempt_curtailed=False)
    assert no_ex["excess_mwh"] == pytest.approx(13.0 + 50 * 0.2)


def test_mpc_does_not_use_future_rt_prices():
    """Changing realised RT prices after hour t0 must not change any decision up to t0."""
    df, bp, ep = _data(days=6), BatteryParams(), EnvParams()
    t0 = 72
    a = baselines.mpc(df, bp, ep)["p_bat_mw"].to_numpy()
    df2 = df.copy(); df2.iloc[t0 + 1:, df2.columns.get_loc("price")] *= 3.0
    b = baselines.mpc(df2, bp, ep)["p_bat_mw"].to_numpy()
    assert np.allclose(a[:t0 + 1], b[:t0 + 1], atol=1e-6)


def test_breakeven_matches_annuity_formula():
    """Break-even capital cost = G·A / [(1 + oA)E], with the paper's main case giving 497 CNY/kWh."""
    G, r, n, o, E = 2_347_341.318, 0.06, 15, 0.015, 40_000.0
    A = (1 - (1 + r) ** -n) / r
    be = G * A / ((1 + o * A) * E)
    assert round(be) == 497
    cf = economics.project_cashflow(be * E, G, o * be * E, n)
    assert abs(economics.npv(r, cf)) < 1.0


@pytest.mark.skipif(not (ROOT / "results/extra_work/daily_base").exists(), reason="daily results not present")
def test_bootstrap_is_reproducible():
    """The bootstrap uses a fixed seed, so two runs give identical intervals."""
    outs = []
    for k in range(2):
        f = pathlib.Path(tempfile.mkdtemp()) / "b.csv"
        subprocess.run([sys.executable, str(ROOT / "scripts/extra/bootstrap_robust.py"), str(ROOT / "results/extra_work/daily_base"), "40"],
                       check=True, capture_output=True, env={**os.environ, "BOOT_OUT": str(f)})
        outs.append(pd.read_csv(f))
    pd.testing.assert_frame_equal(outs[0], outs[1])
