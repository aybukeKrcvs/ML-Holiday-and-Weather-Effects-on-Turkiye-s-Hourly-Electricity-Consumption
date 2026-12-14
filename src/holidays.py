"""Build a day-level holiday table (one row per calendar day) from:
  * fixed national holidays (rules below, same date every year)
  * data/holidays_religious.csv, filled by the team from the Resmi Gazete
"""
import pandas as pd

from config import END_DATE, ROOT, START_DATE

# Fixed national holidays (month, day). 15 Temmuz has been an official holiday since 2017.
NATIONAL_HOLIDAYS = {
    (1, 1): "new_year",
    (4, 23): "23_nisan",
    (5, 1): "labour_day",
    (5, 19): "19_mayis",
    (7, 15): "15_temmuz",
    (8, 30): "30_agustos",
    (10, 29): "29_ekim",
}
NATIONAL_ARIFE = {(10, 28)}  # 28 Ekim afternoon is a half day off


def load_religious(path=ROOT / "data" / "holidays_religious.csv") -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", dtype=str)
    if len(df) < 16:
        print(f"[warn] holidays_religious.csv has {len(df)} rows, expected 16 for 2018-2025")
    for col in ["arife_date", "start_date", "end_date", "extended_start", "extended_end"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def build_holiday_table() -> pd.DataFrame:
    days = pd.DataFrame({"date": pd.date_range(START_DATE, END_DATE, freq="D")})
    days["is_national_holiday"] = [
        int((d.month, d.day) in NATIONAL_HOLIDAYS) for d in days["date"]
    ]
    days["is_arife"] = [int((d.month, d.day) in NATIONAL_ARIFE) for d in days["date"]]
    days["religious_type"] = "none"      # none / ramazan / kurban
    days["religious_day_index"] = 0      # 1 = first holiday day, 2 = second, ...
    days["is_extended_holiday"] = 0      # inside an administrative-leave extension
    days["is_bridge_day"] = 0            # extension day that would otherwise be a workday
    days["post_religious_week"] = 0      # 1-7 days after a religious holiday (lag-168 distorted)

    days = days.set_index("date")
    for _, h in load_religious().iterrows():
        rng = pd.date_range(h["start_date"], h["end_date"], freq="D")
        days.loc[rng, "religious_type"] = h["holiday"]
        days.loc[rng, "religious_day_index"] = range(1, len(rng) + 1)
        if pd.notna(h["arife_date"]):
            days.loc[h["arife_date"], "is_arife"] = 1
        last_day = h["end_date"]
        if pd.notna(h["extended_start"]) and pd.notna(h["extended_end"]):
            ext = pd.date_range(h["extended_start"], h["extended_end"], freq="D")
            days.loc[ext, "is_extended_holiday"] = 1
            bridge = [d for d in ext if d not in rng and d.dayofweek < 5]
            days.loc[bridge, "is_bridge_day"] = 1
            last_day = max(last_day, h["extended_end"])
        after = pd.date_range(last_day + pd.Timedelta(days=1), periods=7, freq="D")
        after = [d for d in after if d in days.index]
        days.loc[after, "post_religious_week"] = 1

    days["is_religious_holiday"] = (days["religious_type"] != "none").astype(int)
    # A full day off: official holiday or bridge day (used for the lag-is-holiday flags)
    days["is_day_off"] = (
        days["is_religious_holiday"] | days["is_national_holiday"] | days["is_bridge_day"]
    ).astype(int)
    return days.reset_index()


if __name__ == "__main__":
    t = build_holiday_table()
    print(t[t["is_day_off"] == 1].head(20))
