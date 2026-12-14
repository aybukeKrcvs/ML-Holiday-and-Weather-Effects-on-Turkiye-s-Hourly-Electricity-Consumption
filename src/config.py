"""Shared settings for the whole pipeline. Change values here, not inside the scripts."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

# Read EPIAS_USERNAME / EPIAS_PASSWORD from ceng463/.env if it exists.
# Variables already set in the terminal take priority (override=False).
load_dotenv(ROOT / ".env", override=False)
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Study period (local Türkiye time, UTC+03:00, no DST since 2016)
START_DATE = "2018-01-01"
END_DATE = "2025-12-31"

# Chronological split used later in modelling (kept here so every script agrees)
TRAIN_END = "2023-12-31 23:00"
VAL_END = "2024-12-31 23:00"

# Seven large cities for the weather average (lat, lon)
CITIES = {
    "istanbul": (41.01, 28.98),
    "izmir": (38.42, 27.14),
    "antalya": (36.90, 30.70),
    "ankara": (39.93, 32.86),
    "samsun": (41.29, 36.33),
    "erzurum": (39.90, 41.27),
    "gaziantep": (37.07, 37.38),
}
# Regional population shares, TÜİK ADNKS, mean of 2018-2023 (training years only)
CITY_WEIGHTS = {
    "istanbul": 0.3088,   # Marmara
    "izmir": 0.1278,      # Ege
    "antalya": 0.1282,    # Akdeniz
    "ankara": 0.1596,     # İç Anadolu
    "samsun": 0.0950,     # Karadeniz
    "erzurum": 0.0718,    # Doğu Anadolu
    "gaziantep": 0.1088,  # Güneydoğu Anadolu
}

# Degree-hour base temperatures in deg C (a common choice, document it in the report)
HEATING_BASE = 18.0
COOLING_BASE = 22.0

# Forecast setting: every hour is predicted 24 h ahead, so features may only use
# load values up to t-24.
HORIZON = 24

# Short gaps (<= this many consecutive hours) are interpolated, longer ones stay NaN
MAX_INTERPOLATE_HOURS = 3

# Unusual periods to flag in EDA. Fill the exact ranges as a team and cite the source.
SPECIAL_PERIODS = {
    # "covid_lockdown_2020": ("2020-04-11", "2020-05-31"),  # TODO: verify dates
    # "earthquake_2023": ("2023-02-06", "2023-02-28"),      # TODO: agree on end date
}
