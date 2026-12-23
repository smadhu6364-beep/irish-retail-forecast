"""Fetch the CSO Retail Sales Index (RSM08, base 2021=100) via the PxStat API.

We use 'Value Unadjusted': the raw monthly signal a retailer's cash and stock
planning actually faces (seasonality included), not the smoothed headline.
"""
from pathlib import Path
import json
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "rsm08_value_unadjusted.csv"
URL = "https://ws.cso.ie/public/api.restful/PxStat.Data.Cube_API.ReadDataset/RSM08/JSON-stat/2.0/en"
STAT = "RSM08C01"  # Retail Sales Index Value Unadjusted

SECTORS = {
    "X1320": "All retail (excl. motor)",
    "X1340": "Food",
    "4719": "Department stores",
    "X1390": "Clothing & footwear",
    "X1380": "Electrical goods",
    "X1430": "Pharmacy & cosmetics",
    "5630": "Bars",
    "4730": "Automotive fuel",
}


def parse_jsonstat(d: dict) -> pd.DataFrame:
    ids, size = d["id"], d["size"]
    cats = [list(d["dimension"][k]["category"]["index"]) if isinstance(d["dimension"][k]["category"]["index"], list)
            else sorted(d["dimension"][k]["category"]["index"], key=d["dimension"][k]["category"]["index"].get)
            for k in ids]
    idx = pd.MultiIndex.from_product(cats, names=ids)
    vals = d["value"]
    if isinstance(vals, dict):  # sparse form
        full = [None] * len(idx)
        for k, v in vals.items():
            full[int(k)] = v
        vals = full
    assert len(vals) == len(idx), "JSON-stat size mismatch"
    return pd.DataFrame({"value": vals}, index=idx).reset_index()


def fetch() -> pd.DataFrame:
    with urllib.request.urlopen(URL, timeout=60) as r:
        d = json.loads(r.read().decode())
    df = parse_jsonstat(d)
    tcol = [c for c in df.columns if c.startswith("TLIST")][0]
    scol = [c for c in df.columns if c not in ("STATISTIC", tcol, "value")][0]
    df = df[(df["STATISTIC"] == STAT) & (df[scol].isin(SECTORS))]
    out = pd.DataFrame({
        "month": pd.to_datetime(df[tcol], format="%Y%m"),
        "sector_code": df[scol], "sector": df[scol].map(SECTORS),
        "index": pd.to_numeric(df["value"]),
    }).sort_values(["sector_code", "month"]).reset_index(drop=True)
    CACHE.parent.mkdir(exist_ok=True)
    out.to_csv(CACHE, index=False)
    return out


def load() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["month"], dtype={"sector_code": str})
    return fetch()


if __name__ == "__main__":
    df = fetch()
    print(df.groupby("sector")["month"].agg(["min", "max", "count"]))
    print("missing values:", df["index"].isna().sum())
