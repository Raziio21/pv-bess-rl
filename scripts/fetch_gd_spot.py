"""下载广东现货数据集 GD-Spot v1.1（Zenodo，DOI 10.5281/zenodo.23856339，CC BY 4.0）。

用法：python scripts/fetch_gd_spot.py
输出：data/raw/gd_spot/ 下解压后的全部文件，并打印含 price 字样的表与列名。
使用该数据须在论文中引用数据集 DOI，并阅读包内 RIGHTS.md。
"""
import hashlib
import pathlib
import zipfile

import requests

URL = ("https://zenodo.org/records/23856339/files/"
       "gd_spot_dataset_v1.1_20261101.zip?download=1")
MD5 = "19de70ea537d6cc454a59da31a3e5eb5"


def main() -> None:
    out = pathlib.Path("data/raw/gd_spot")
    out.mkdir(parents=True, exist_ok=True)
    z = out / "gd_spot_v1.1.zip"
    if not z.exists():
        with requests.get(URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    md5 = hashlib.md5(z.read_bytes()).hexdigest()
    print("MD5", md5, "一致" if md5 == MD5 else "不一致，请核对 Zenodo 页面上的校验值")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
        names = zf.namelist()
    print(f"解压 {len(names)} 个文件到 {out}")
    for n in names:
        if any(k in n.lower() for k in ("price", "settle", "dictionary", "readme", "rights")):
            print("  ", n)


if __name__ == "__main__":
    main()
