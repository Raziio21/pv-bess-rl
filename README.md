# pv-bess-rl

Code and derived results for the paper *How contract-for-difference design and spot settlement shape the value of co-located battery storage: theory and evidence from Guangdong, China* (Liu, Wen, Yang).

The model simulates a utility PV plant with a co-located battery under Guangdong's 2026 mechanism-price CfD and two-settlement spot rules, and values the battery under different metering rules, strategies and battery sizes.

## Layout

```
run_all.py          rebuilds the tables and figures from data/raw (see below)
src/pvbess/         PV model, battery, settlement, baselines, economics, two-settlement market
scripts/            main experiments, data download and figure scripts
scripts/extra/      later analyses (metering sweep, two-stage bid, sizing grid, support-design matrix, ...)
configs/            plant and province parameters
data/collected/     official reference prices and market statistics collected by the authors
results/            result tables (CSV) and figures written by the scripts
docs/溯源表.md       provenance: which script and result file gives each number in the paper
docs/复现手册.md     step-by-step reproduction notes (Chinese)
tests/              smoke tests on synthetic data
```

## Data

| Data | Source | In this repository |
| --- | --- | --- |
| GD-Spot v1.1 hourly prices, boundary forecasts, weather | Zenodo, DOI 10.5281/zenodo.23856339, CC BY 4.0 | No; `scripts/fetch_gd_spot.py` downloads it |
| Open-Meteo weather for the plant sites | Open-Meteo API, CC BY 4.0 | No; `scripts/fetch_weather.py` downloads it |
| Measured 15-minute PV output (Chen & Xu 2022) | Public GitHub repository of the dataset | No; `python run_all.py --fetch` clones it |
| Official monthly PV reference prices and daily market reports | Guangdong Power Exchange Center announcements | Yes, `data/collected/` |
| Province hourly prices from 24 May 2026 and three-node prices | Compiled by the authors from a third-party site without an open licence | No; cited but not redistributed |

Results on the comparison sample need only the open data. Scripts that use the main sample, which extends past 31 May 2026, also need the third-party series in `data/raw/haolang/`. File hashes are listed in `docs/溯源表.md` so a user holding the files can check them.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q                 # smoke tests, synthetic data
python run_all.py --fetch # download open data, then run every step
python run_all.py --quick # skip the longest robustness scenarios
```

`run_all.py` runs each step in order, prints its run time and stops at the first failure. Results go to `results/` and figures to `results/figs/`. The reinforcement-learning appendix is trained separately with `scripts/train_rl.py`.

Software: Python 3.13; package versions in `requirements.txt`.
