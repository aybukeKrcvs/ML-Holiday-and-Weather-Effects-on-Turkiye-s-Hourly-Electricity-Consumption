# CENG463: Holiday and Weather Effects on Türkiye's Hourly Electricity Demand

## Setup
```bash
pip install -r requirements.txt
copy .env.example .env      # Windows (macOS/Linux: cp .env.example .env)
# then write your EPİAŞ username and password into .env
```

## Run order
```bash
cd src
python fetch_epias.py      # -> data/raw/epias_realtime_consumption.csv, epias_load_estimation_plan.csv
python fetch_weather.py    # -> data/raw/weather_hourly.csv
# fill data/holidays_religious.csv from the Resmi Gazete (16 rows) before the next step
python build_features.py   # -> data/processed/features_hourly.csv
```

## Data sources and terms
- **EPİAŞ Transparency Platform**, real-time consumption (data provider TEİAŞ). The platform
  states that all content and data may be reproduced and used provided the source is cited.
  Raw data is not committed; run `fetch_epias.py` to download it.
- **Open-Meteo Historical Weather API** (ERA5 reanalysis), CC BY 4.0.
  Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **Official holiday calendar**, Resmi Gazete (references in `data/holidays_religious.csv`).

## Feature groups (see `FEATURE_SETS` in `src/build_features.py`)
| Group | Content |
|---|---|
| L | lag_24, lag_168, 7-day and 28-day mean load ending at t-24 |
| A | hour, day of week, month, weekend, cyclic encodings |
| W | 5-city hourly temperature, apparent temperature, humidity, degree-hours, 24 h rolling and daily temperature |
| H | religious and national holidays, arife (afternoon), extension and bridge days, lag-is-day-off flags |

Ablation steps: `A+L` -> `A+L+W` -> `A+L+W+H` (`ABLATION_STEPS`).
`day_type` and `split` columns are for evaluation only and must never be used as features.
