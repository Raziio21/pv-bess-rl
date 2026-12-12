"""下载 AEMO 公开的 NEM 分区电价与需求（5 分钟）月度文件并合并。

用法：python scripts/fetch_nem.py --region NSW --year 2025
输出：data/raw/nem/{REGION}_{YEAR}.csv（列：SETTLEMENTDATE, RRP, TOTALDEMAND）
RRP 单位为澳元/MWh。
"""
import argparse
import io
import pathlib
import time

import pandas as pd
import requests

URL = "https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}1.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="NSW", choices=["NSW", "QLD", "SA", "TAS", "VIC"])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--out", default="data/raw/nem")
    a = ap.parse_args()

    frames = []
    for m in range(1, 13):
        ym = f"{a.year}{m:02d}"
        url = URL.format(ym=ym, region=a.region)
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code != 200:
            print(f"{ym}: HTTP {r.status_code}，跳过")
            continue
        df = pd.read_csv(io.StringIO(r.text))
        frames.append(df)
        print(f"{ym}: {len(df)} 行")
        time.sleep(1)
    if not frames:
        raise SystemExit("没有下载到任何月份，请在浏览器里打开 AEMO 的 Aggregated price and demand 页面手动下载")
    out = pd.concat(frames, ignore_index=True)
    out["SETTLEMENTDATE"] = pd.to_datetime(out["SETTLEMENTDATE"])
    out = out.sort_values("SETTLEMENTDATE").drop_duplicates("SETTLEMENTDATE")
    path = pathlib.Path(a.out)
    path.mkdir(parents=True, exist_ok=True)
    f = path / f"{a.region}_{a.year}.csv"
    out.to_csv(f, index=False)
    step = out["SETTLEMENTDATE"].diff().mode().iloc[0]
    print(f"已保存 {f}：{len(out)} 行，时间步长 {step}，"
          f"负电价占比 {100 * (out['RRP'] < 0).mean():.1f}%")


if __name__ == "__main__":
    main()
