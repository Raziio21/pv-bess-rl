# Metered-PV check (Section 5, Table 9)

Data: Lin et al. (2025), HKUST 60 rooftop PV systems, Dryad doi:10.5061/dryad.m37pvmd99 (unzip Dataset.zip to HKDIR).

1. `python load_hk.py HKDIR`        -> hk_hourly_kwh.pkl (hourly energy per station)
2. `python validate.py HKDIR`       -> validation.csv, diurnal.csv, fleet_end.pkl (37 stations at 15-min, normalised)
3. `python make_override.py`        -> override_2022.csv, override_2023.csv (energy-matched, persistence forecast)
   (perfect-forecast variants: copy pv_mw into pv_fcst -> override_YYYY_pf.csv)
4. For each override: `PVBESS_PV_OVERRIDE=override_2022.csv PVBESS_TAG=_hk2022 python scripts/factorial.py DATAROOT ext 2`
5. `python summ.py`                 -> factorial_compare.csv (Table 9)

Scripts hard-code /home/claude paths from the sandbox run; edit the paths at the top before rerunning.
