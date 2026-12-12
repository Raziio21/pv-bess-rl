"""Download hourly weather for the case cities from Open-Meteo (run on a machine with internet).

Writes data/raw/openmeteo/<city>.csv with ERA5 reanalysis (actual) and the previous-day forecast
(issued the day before delivery, i.e. available before the day-ahead offer deadline).
Times are Beijing time (Asia/Shanghai), hour-beginning labels as returned by Open-Meteo.
"""
import csv, json, pathlib, sys, time, urllib.request

CITIES = {"zhanjiang": (21.27, 110.36), "guangzhou": (23.13, 113.26)}
START, END = "2025-01-01", "2026-11-20"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data/raw/openmeteo"


def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:  # network hiccup: retry
            print("retry", k, e, flush=True)
            time.sleep(5 * (k + 1))
    raise SystemExit("download failed: " + url)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        base = f"latitude={lat}&longitude={lon}&start_date={START}&end_date={END}&timezone=Asia%2FShanghai&wind_speed_unit=ms"
        a = get("https://archive-api.open-meteo.com/v1/archive?" + base +
                "&models=era5&hourly=shortwave_radiation,temperature_2m,wind_speed_10m")["hourly"]
        f = get("https://previous-runs-api.open-meteo.com/v1/forecast?" + base +
                "&hourly=shortwave_radiation_previous_day1,temperature_2m_previous_day1,"
                "wind_speed_10m_previous_day1,shortwave_radiation_previous_day2")["hourly"]
        fi = {t: i for i, t in enumerate(f["time"])}
        path = OUT / f"{city}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "ghi_era5", "temp_era5", "wind_era5",
                        "ghi_fc_d1", "temp_fc_d1", "wind_fc_d1", "ghi_fc_d2"])
            for i, t in enumerate(a["time"]):
                j = fi.get(t)
                fc = [f[k][j] if j is not None else None for k in
                      ("shortwave_radiation_previous_day1", "temperature_2m_previous_day1",
                       "wind_speed_10m_previous_day1", "shortwave_radiation_previous_day2")]
                w.writerow([t, a["shortwave_radiation"][i], a["temperature_2m"][i], a["wind_speed_10m"][i], *fc])
        print(city, len(a["time"]), "rows ->", path, flush=True)


if __name__ == "__main__":
    main()
