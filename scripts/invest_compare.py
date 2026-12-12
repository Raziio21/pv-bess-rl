"""Investment metrics for the comparison-sample strategy table (main_results.csv -> investment_two_settlement.csv).
Usage: python scripts/invest_compare.py ROOT [RESULTS_DIR]"""
import sys, pathlib, pandas as pd
root = sys.argv[1]; res = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else pathlib.Path(root) / "results")
sys.path.insert(0, str(pathlib.Path(root) / "scripts")); sys.path.insert(0, str(pathlib.Path(root) / "src"))
sys.argv = [sys.argv[0], root]
import robustness as R
t = pd.read_csv(res / "main_results.csv")
inv = R.investment(t.assign(group="两部制", scenario=t.plant + " " + t["mode"], power_mw=20.0, energy_mwh=40.0))
out = res / "investment_two_settlement.csv"
if __name__ == "__main__":
    import os
    tgt = os.environ.get("INV_OUT", str(out)); inv.to_csv(tgt, index=False, encoding="utf-8-sig"); print(inv.round(2).to_string())
