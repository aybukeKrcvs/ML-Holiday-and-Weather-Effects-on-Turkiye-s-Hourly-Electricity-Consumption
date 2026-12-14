"""Download hourly historical weather for seven cities from the Open-Meteo Historical
Weather API (ERA5-based reanalysis).

Licence: CC BY 4.0. Cite: Zippenfenig, P. (2023). Open-Meteo.com Weather API.
Zenodo. https://doi.org/10.5281/zenodo.7970649

Usage:
    python src/fetch_weather.py
"""
import time

import pandas as pd
import requests

from config import CITIES, END_DATE, RAW_DIR, START_DATE

URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ["temperature_2m", "apparent_temperature", "relative_humidity_2m"]


def fetch_city(name: str, lat: float, lon: float) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(VARIABLES),
        "timezone": "Europe/Istanbul",  # timestamps come back in local time, same as EPİAŞ
    }
    r = requests.get(URL, params=params, timeout=120)
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["city"] = name
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in CITIES.items():
        df = fetch_city(name, lat, lon)
        print(f"{name}: {len(df)} rows, {df[VARIABLES].isna().sum().sum()} missing values")
        frames.append(df)
        time.sleep(1)
    # Long format: one row per (datetime, city). Averaging happens in build_features.py
    pd.concat(frames).to_csv(RAW_DIR / "weather_hourly.csv", index=False)
    print("saved weather_hourly.csv")


if __name__ == "__main__":
    main()
