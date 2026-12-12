"""Analyses added on 28 Nov 2026 (self-review): Table S7 bootstrap, GD-Spot-only window, Table S8 day-ahead
forecasts, Table 4 metering-rule sweep and decision analysis. Usage: python scripts/extra/run_extra.py DATAROOT"""
import os, sys, subprocess, pathlib
HERE = pathlib.Path(__file__).parent; REPO = HERE.parents[1]; ROOT = sys.argv[1]
W = REPO / "results" / "extra_work"; W.mkdir(parents=True, exist_ok=True)
def run(args, **env):
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    print(">>", " ".join(map(str, args)), env, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=REPO, env=e, check=True)
fac = [REPO / "scripts/factorial.py", ROOT, "ext", "2"]
run(fac, PVBESS_DAILY=W / "daily_base", PVBESS_TAG="_check")                       # same as Table 3, plus daily series
run([HERE / "bootstrap_effects.py", W / "daily_base", 5000])                         # Table S7
run(fac, PVBESS_WIN="2026-01-01,2026-06-01", PVBESS_TAG="_gdspot_only")             # GD-Spot-only window
run([HERE / "da_forecast.py", ROOT, W / "da_fc_gbm.csv"])                            # Table S8, learned forecast
run([HERE / "da_forecast.py", ROOT, W / "da_fc_bnd.csv", "boundary"])                # Table S8, with boundary forecasts
run(fac, PVBESS_DA_METHOD="model", PVBESS_DA_FC=W / "da_fc_gbm.csv", PVBESS_TAG="_da_gbm")
run(fac, PVBESS_DA_METHOD="perfect", PVBESS_TAG="_da_perfect")
for tag, extra in (("_ja_naive", {}), ("_ja_bnd", {"PVBESS_DA_METHOD": "model", "PVBESS_DA_FC": W / "da_fc_bnd.csv"}),
                   ("_ja_perfect", {"PVBESS_DA_METHOD": "perfect"})):
    run(fac, PVBESS_WIN="2026-01-01,2026-05-01", PVBESS_TAG=tag, **extra)
run([HERE / "k_sweep.py", ROOT])                                                     # Table 4 and decision analysis
