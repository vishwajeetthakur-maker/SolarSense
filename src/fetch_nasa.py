"""Optional: download REAL NASA POWER daily data for every zone (needs internet).
Writes data/raw/nasa_power_daily.parquet, which pipeline.py then uses automatically."""
import time
import pandas as pd
import requests
from pipeline import RAW, build_zones

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = "ALLSKY_SFC_SW_DWN,T2M,WS2M,RH2M"


def fetch(lat, lon, start="20190101", end="20231231"):
    r = requests.get(URL, params={"parameters": PARAMS, "community": "RE", "longitude": lon,
                                  "latitude": lat, "start": start, "end": end, "format": "JSON"}, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999, pd.NA).ffill().astype(float).rename_axis("date").reset_index()


if __name__ == "__main__":
    zones, frames = build_zones(), []
    for i, z in enumerate(zones.itertuples(), 1):
        d = fetch(z.lat, z.lon)
        d.insert(0, "zone_id", z.zone_id)
        d["lat"], d["lon"] = z.lat, z.lon
        frames.append(d)
        print(i, "/", len(zones))
        time.sleep(0.3)
    pd.concat(frames).to_parquet(RAW / "nasa_power_daily.parquet")
