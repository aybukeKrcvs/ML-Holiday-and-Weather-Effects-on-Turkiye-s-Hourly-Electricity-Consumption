# CENG463: Holiday and Weather Effects on Türkiye's Hourly Electricity Demand

## Setup
```bash
# tested with Python 3.11.9
pip install -r requirements.txt
copy .env.example .env      # Windows (macOS/Linux: cp .env.example .env)
# then write your EPİAŞ username and password into .env
```

## Run order (M2 + M3)
```bash
cd src
python fetch_epias.py                 # -> data/raw/epias_realtime_consumption.csv, epias_load_estimation_plan.csv
python fetch_weather.py               # -> data/raw/weather_hourly.csv (seven cities)
python compute_population_weights.py  # -> data/population_weights.csv, CITY_WEIGHTS for config.py
# fill data/holidays_religious.csv (16 rows) and admin_leave_days in data/holidays_national.csv
python check_holidays.py              # checks the holiday tables (training years) -> results/eda/holidays/train_only/
python build_features.py              # -> data/processed/features_hourly.csv
python eda.py                         # M2 data audit, outlier tables, figures F1-F6 (training years only)
python baseline.py                    # M2 baseline checks & metrics -> results/baseline/
python m3_common.py                   # M3 seasonal naive reference & summary table -> results/m3/
python m3_linear.py                   # M3 ElasticNet (raw & relative)
python m3_hgb.py                      # M3 HistGradientBoosting (raw & relative)
python m3_rf.py                       # M3 RandomForest (raw & relative)
# ablation steps (A+B+C+D is run above):
#   python m3_linear.py --features A   (and A+B, A+B+C); the same for m3_hgb.py
python m3_ablation.py                 # M3 feature ablation summary & figure
python m3_diagnostics.py              # M3 train-val gap & 2024 true residual plots
python m3_target_figure.py            # M3 raw vs. relative target figure
```
Or open `notebooks/M2_EDA_and_Baseline.ipynb` (M2) and `notebooks/M3_Model_Comparison.ipynb` (M3) and click **Run All**.

## Forecast setting
All 24 hours of day D are forecast on day D-1 at 10:00. Load features therefore use values
up to the same hour of D-2 (`HORIZON = 48` in `config.py`): `lag_48`, `lag_168`, and 7-/28-day
mean load ending at t-48.

## Data sources and terms
See `data/README.md` for every file, its source, licence and download date.

## Feature groups (`FEATURE_SETS` in `src/build_features.py`)
| Group | Content |
|---|---|
| A | calendar (hour, day of week, month, weekend, cyclic encodings) + lagged load (lag_48, lag_168, level_7d, level_28d) |
| B | weather: temperature, apparent temperature, humidity, degree-hours, 24 h rolling and daily temperature; computed per city, then weighted by regional population (seven cities) |
| C | national holidays: holiday, arife (28 Ekim, full day), bridge day, extended day, break length |
| D | religious holidays: holiday, Ramazan/Kurban, day index, arife (full day), bridge day, extended day, break length; lag_48 / lag_168 falls on a day off |

Ablation steps (`ABLATION_STEPS`): `A` -> `A+B` -> `A+B+C` -> `A+B+C+D`.
`day_type`, `split` and `special_period` are for evaluation only and must never be used as features.
