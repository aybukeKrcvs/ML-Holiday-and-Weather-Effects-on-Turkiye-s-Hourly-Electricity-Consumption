f"""Merge consumption, weather and holidays into one hourly table with all feature groups.

Forecast setting: each hour t is predicted 24 hours ahead, so load-based features only use
values up to t-24. Weather at hour t is observed weather, used as a stand-in for a perfect
weather forecast (a limitation stated in the report).

No model is fitted here and no statistic is computed across the split boundaries except
backward-looking rolling windows, so this step cannot leak test information. Scalers are
fitted later inside the scikit-learn Pipeline on training data only.

Usage:
    python src/build_features.py
"""
import numpy as np
import pandas as pd

from config import (COOLING_BASE, END_DATE, HEATING_BASE, HORIZON, MAX_INTERPOLATE_HOURS,
                    PROCESSED_DIR, RAW_DIR, SPECIAL_PERIODS, START_DATE, TRAIN_END, VAL_END)
from holidays import build_holiday_table

# Feature groups for the ablation: A+L -> A+L+W -> A+L+W+H
FEATURE_SETS = {
    "L": ["lag_24", "lag_168", "level_7d", "level_28d"],
    "A": ["hour", "dayofweek", "month", "is_weekend",
          "hour_sin", "hour_cos", "doy_sin", "doy_cos"],
    "W": ["temp", "apparent_temp", "humidity", "hdh", "cdh",
          "temp_roll24", "temp_day_mean", "temp_day_min", "temp_day_max", "hdd_day", "cdd_day"],
    "H": ["is_religious_holiday", "is_ramazan", "is_kurban", "religious_day_index",
          "is_arife", "is_arife_afternoon", "is_extended_holiday", "is_bridge_day",
          "is_national_holiday", "lag24_is_day_off", "lag168_is_day_off"],
}
ABLATION_STEPS = {
    "A+L": FEATURE_SETS["A"] + FEATURE_SETS["L"],
    "A+L+W": FEATURE_SETS["A"] + FEATURE_SETS["L"] + FEATURE_SETS["W"],
    "A+L+W+H": FEATURE_SETS["A"] + FEATURE_SETS["L"] + FEATURE_SETS["W"] + FEATURE_SETS["H"],
}


# ---------------------------------------------------------------- consumption
def load_consumption() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "epias_realtime_consumption.csv", parse_dates=["datetime"])
    n_dup = df["datetime"].duplicated().sum()
    if n_dup:
        print(f"[clean] {n_dup} duplicated hours, keeping the first value")
        df = df.drop_duplicates("datetime", keep="first")

    full_index = pd.date_range(START_DATE, f"{END_DATE} 23:00", freq="h")
    df = df.set_index("datetime").reindex(full_index)
    df.index.name = "datetime"
    y = df["realtime_consumption"]

    missing = y.isna()
    print(f"[clean] {missing.sum()} missing hours before interpolation")
    df["was_interpolated"] = missing.astype(int)
    df["load"] = y.interpolate(limit=MAX_INTERPOLATE_HOURS, limit_area="inside")
    df.loc[df["load"].notna() & ~missing, "was_interpolated"] = 0
    print(f"[clean] {df['load'].isna().sum()} hours still missing (gaps > {MAX_INTERPOLATE_HOURS} h)")

    # Sanity check: every day should have 24 rows with values
    per_day = df["load"].notna().groupby(df.index.date).sum()
    bad = per_day[per_day != 24]
    if len(bad):
        print(f"[check] {len(bad)} days without 24 valid hours, first: {list(bad.index[:5])}")
    return df[["load", "was_interpolated"]]


# ---------------------------------------------------------------- feature groups
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group L. Everything is shifted by at least HORIZON hours, so only past load is used.
    lag_168 is the seasonal naive forecast and also carries the long-term demand level."""
    known = df["load"].shift(HORIZON)                      # latest value known at forecast time
    df["lag_24"] = known
    df["lag_168"] = df["load"].shift(168)
    df["level_7d"] = known.rolling(168, min_periods=168).mean()
    df["level_28d"] = known.rolling(28 * 24, min_periods=28 * 24).mean()
    # Alternative target for the trend check: load relative to its recent level.
    # Predict ratio, then multiply back by level_7d to get MWh.
    df["target_ratio"] = df["load"] / df["level_7d"]
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group A."""
    idx = df.index
    df["hour"] = idx.hour
    df["dayofweek"] = idx.dayofweek
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    doy = idx.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group W: hourly seven-city averages plus daily aggregates and a 24 h rolling mean."""
    w = pd.read_csv(RAW_DIR / "weather_hourly.csv", parse_dates=["datetime"])
    w = (w.groupby("datetime")[["temperature_2m", "apparent_temperature", "relative_humidity_2m"]]
           .mean()
           .rename(columns={"temperature_2m": "temp",
                            "apparent_temperature": "apparent_temp",
                            "relative_humidity_2m": "humidity"}))
    df = df.join(w, how="left")

    df["hdh"] = (HEATING_BASE - df["temp"]).clip(lower=0)   # heating degree-hours
    df["cdh"] = (df["temp"] - COOLING_BASE).clip(lower=0)   # cooling degree-hours
    # Buildings react with delay (thermal inertia): mean of the last 24 hours incl. t
    df["temp_roll24"] = df["temp"].rolling(24, min_periods=24).mean()

    # Daily aggregates of the same calendar day. In a real day-ahead setting these would
    # come from the weather forecast for that day, so we treat them like hourly weather.
    day = df.index.normalize()
    g = df.groupby(day)["temp"]
    df["temp_day_mean"] = g.transform("mean")
    df["temp_day_min"] = g.transform("min")
    df["temp_day_max"] = g.transform("max")
    df["hdd_day"] = (HEATING_BASE - df["temp_day_mean"]).clip(lower=0)
    df["cdd_day"] = (df["temp_day_mean"] - COOLING_BASE).clip(lower=0)
    return df


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group H, plus a day_type column that is used only for reporting errors."""
    h = build_holiday_table().set_index("date")
    df = df.join(h, on=df.index.normalize())
    df["is_ramazan"] = (df["religious_type"] == "ramazan").astype(int)
    df["is_kurban"] = (df["religious_type"] == "kurban").astype(int)
    df["is_arife_afternoon"] = ((df["is_arife"] == 1) & (df.index.hour >= 13)).astype(int)
    # Tells the model that its lag value comes from a day off and is therefore misleading
    df["lag24_is_day_off"] = df["is_day_off"].shift(24).fillna(0).astype(int)
    df["lag168_is_day_off"] = df["is_day_off"].shift(168).fillna(0).astype(int)

    df["day_type"] = np.select(
        [df["is_religious_holiday"] == 1, df["is_arife"] == 1,
         df["is_national_holiday"] == 1, df["post_religious_week"] == 1],
        ["religious_holiday", "arife", "national_holiday", "post_religious_week"],
        default="ordinary",
    )
    return df


def add_bookkeeping(df: pd.DataFrame) -> pd.DataFrame:
    df["split"] = np.select(
        [df.index <= TRAIN_END, df.index <= VAL_END], ["train", "val"], default="test"
    )
    df["special_period"] = "none"
    for name, (a, b) in SPECIAL_PERIODS.items():
        df.loc[a:f"{b} 23:00", "special_period"] = name
    return df


def main() -> None:
    df = load_consumption()
    df = add_lag_features(df)
    df = add_calendar_features(df)
    df = add_weather_features(df)
    df = add_holiday_features(df)
    df = add_bookkeeping(df)

    # The first 28 days have no level_28d, drop rows where target or L features are missing
    before = len(df)
    df = df.dropna(subset=["load"] + FEATURE_SETS["L"])
    print(f"[build] dropped {before - len(df)} rows without target or lag features")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "features_hourly.csv")
    print(f"[build] saved {len(df)} rows x {df.shape[1]} columns")
    print(df["split"].value_counts().to_string())
    print(df["day_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
