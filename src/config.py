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

# Forecast setting (proposal): all 24 hours of day D are forecast on day D-1 at 10:00.
# At that moment day D-1 is only partly known, so the latest complete day is D-2.
# A fixed shift of 48 h maps every hour of D to the same hour of D-2, which is always
# known at D-1 10:00 (D 23:00 -> D-2 23:00). A 24 h shift would use D-1 afternoon hours
# that have not happened yet at 10:00 (leakage).
HORIZON = 48

# Short gaps (<= this many consecutive hours) are interpolated, longer ones stay NaN
MAX_INTERPOLATE_HOURS = 3

# Unusual periods to flag in EDA. Fill the exact ranges as a team and cite the source.
# These are NOT features (they could not be known in advance); they are used to flag,
# analyse or exclude unusual training periods.
SPECIAL_PERIODS = {
    # COVID-19: first case 11 Mar 2020, controlled normalisation from 1 Jun 2020.
    # Weekly data (2020 vs 2019) shows the drop from late March and a partial recovery
    # only in July, so the end date is a team decision (see report).
    "covid_first_wave_2020": ("2020-03-11", "2020-05-31"),
    # Ministry of Interior "Tam Kapanma" circular: 29 Apr 2021 19:00 - 17 May 2021 05:00
    "covid_full_lockdown_2021": ("2021-04-29", "2021-05-16"),
    # TEİAŞ electricity restriction for industrial zones after the Iranian gas cut,
    # from 24 Jan 2022, lifted 29 Jan 2022 (Ministry of Energy announcement)
    "industry_power_cut_2022": ("2022-01-24", "2022-01-28"),
    # Kahramanmaraş earthquakes 6 Feb 2023 (AFAD); end date = team decision (see report)
    "earthquake_2023": ("2023-02-06", "2023-03-05"),
}
