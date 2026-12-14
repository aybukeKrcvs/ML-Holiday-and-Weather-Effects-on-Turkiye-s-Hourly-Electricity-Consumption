"""Build a day-level holiday table (one row per calendar day) from two separate sources:
  * data/holidays_national.csv   national (secular) holidays, fixed dates from Law 2429
  * data/holidays_religious.csv  Ramazan and Kurban Bayramı, moving dates from Resmi Gazete

Only facts from official sources are typed by hand: holiday dates, the arife date and the
administrative-leave days listed in the Presidential circular (admin_leave_days). Everything
else is derived here:

  break        = the longest run of consecutive days off that contains the official holiday,
                 where a day is off if it is an official holiday day (of either type), an
                 admin-leave day or a weekend day
  bridge day   = admin-leave day that is a weekday (would otherwise be a working day)
  extended day = day inside the break that is NOT an official holiday day
                 (bridge days + weekends attached to the holiday)
  break_length = number of days in the break (e.g. 4, 6 or 9)

Example, bayram Tue-Fri, arife Monday:
  no admin leave           -> break Tue..Sun (6 days), extended = Sat, Sun, no bridge
  admin leave on Monday    -> break Sat..Sun (9 days), extended = Sat, Sun, Mon, Sat, Sun,
                              bridge = Mon (arife afternoon flag stays on as well)
"""
import pandas as pd

from config import END_DATE, ROOT, START_DATE

DATE_COLS = ["date", "arife_date", "start_date", "end_date"]


def _parse_date(value: str, name: str, col: str, row: int) -> pd.Timestamp:
    """Accept only YYYY-MM-DD. Excel often rewrites dates as 4/23/2018 or 23.04.2018 when it
    saves a CSV, and silently guessing the day/month order would corrupt the table."""
    try:
        return pd.to_datetime(value.strip(), format="%Y-%m-%d")
    except ValueError:
        raise ValueError(
            f"{name}, data row {row + 1}, column '{col}': '{value}' is not YYYY-MM-DD. "
            "Edit the file in a text editor (VS Code / Notepad), not Excel.") from None


def _read(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / name, comment="#", dtype=str).fillna("")
    for col in DATE_COLS:
        if col in df:
            df[col] = [_parse_date(v, name, col, i) if v.strip() else pd.NaT
                       for i, v in enumerate(df[col])]
    df["admin_leave_days"] = [
        [_parse_date(x, name, "admin_leave_days", i) for x in v.split(";") if x.strip()]
        for i, v in enumerate(df["admin_leave_days"])]
    return df


def load_national() -> pd.DataFrame:
    return _read("holidays_national.csv")


def load_religious() -> pd.DataFrame:
    df = _read("holidays_religious.csv")
    if len(df) < 16:
        print(f"[warn] holidays_religious.csv has {len(df)} rows, expected 16 for 2018-2025")
    return df


def find_break(official: list, admin: list, other_off: set = frozenset()) -> list:
    """Grow outwards from the official days while the neighbouring day is also off
    (weekend, admin leave, or any other holiday in other_off, e.g. 15 Temmuz right after
    a Kurban Bayramı). Returns all days of the break in order."""
    for d in admin:
        if d.day_of_week >= 5:
            print(f"[warn] admin-leave day {d:%Y-%m-%d} is a weekend day. Weekends are added "
                  "automatically, remove it (did you copy the arife date?)")
    off = set(official) | set(admin) | set(other_off)

    def is_off(d):
        return d in off or d.day_of_week >= 5

    start, end = min(official), max(official)
    while is_off(start - pd.Timedelta(days=1)):
        start -= pd.Timedelta(days=1)
    while is_off(end + pd.Timedelta(days=1)):
        end += pd.Timedelta(days=1)
    for d in admin:
        if not start <= d <= end:
            print(f"[warn] admin-leave day {d:%Y-%m-%d} is not connected to the holiday "
                  f"{min(official):%Y-%m-%d}, check the circular")
    return list(pd.date_range(start, end, freq="D"))


def _mark(days, prefix, official, admin, arife, other_off=frozenset()):
    inside = lambda ds: [d for d in ds if d in days.index]  # noqa: E731
    days.loc[inside(official), f"is_{prefix}_holiday"] = 1
    if pd.notna(arife) and arife in days.index:
        days.loc[arife, f"is_{prefix}_arife"] = 1
    brk = find_break(official, admin, other_off)
    extended = [d for d in brk if d not in official]
    bridge = [d for d in admin if d.day_of_week < 5]
    days.loc[inside(extended), f"is_{prefix}_extended"] = 1
    days.loc[inside(bridge), f"is_{prefix}_bridge_day"] = 1
    days.loc[inside(brk), f"{prefix}_break_length"] = len(brk)
    return brk


def build_holiday_table() -> pd.DataFrame:
    days = pd.DataFrame(index=pd.date_range(START_DATE, END_DATE, freq="D"))
    days.index.name = "date"
    for prefix in ["national", "religious"]:
        for col in ["holiday", "arife", "extended", "bridge_day"]:
            days[f"is_{prefix}_{col}"] = 0
        days[f"{prefix}_break_length"] = 0
    days["religious_type"] = "none"      # none / ramazan / kurban
    days["religious_day_index"] = 0      # 1 = first official holiday day, 2 = second, ...
    days["post_religious_week"] = 0      # 7 days after the religious break (lag-168 distorted)

    nat, rel = load_national(), load_religious()
    rel["official"] = [list(pd.date_range(a, b, freq="D"))
                       for a, b in zip(rel["start_date"], rel["end_date"])]
    # Every official holiday or admin-leave day of either type. A break may run across
    # both types, so each break is grown through all of them.
    all_off = set(nat["date"])
    for col in [nat["admin_leave_days"], rel["admin_leave_days"], rel["official"]]:
        for lst in col:
            all_off.update(lst)

    for _, h in nat.iterrows():
        _mark(days, "national", [h["date"]], h["admin_leave_days"], h["arife_date"], all_off)

    for _, h in rel.iterrows():
        official = h["official"]
        brk = _mark(days, "religious", official, h["admin_leave_days"], h["arife_date"], all_off)
        inside = [d for d in official if d in days.index]
        days.loc[inside, "religious_type"] = h["holiday"]
        days.loc[inside, "religious_day_index"] = [official.index(d) + 1 for d in inside]
        after = pd.date_range(brk[-1] + pd.Timedelta(days=1), periods=7, freq="D")
        days.loc[[d for d in after if d in days.index], "post_religious_week"] = 1

    # A full day off on a weekday because of a holiday (used for lag flags and EDA checks)
    days["is_day_off"] = (
        days["is_national_holiday"] | days["is_national_bridge_day"]
        | days["is_religious_holiday"] | days["is_religious_bridge_day"]
    ).astype(int)
    overlap = days[(days["is_national_holiday"] == 1) & (days["is_religious_holiday"] == 1)]
    if len(overlap):
        print(f"[info] {len(overlap)} days are both national and religious holidays: "
              f"{[d.strftime('%Y-%m-%d') for d in overlap.index]}")
    return days.reset_index()


if __name__ == "__main__":
    t = build_holiday_table().set_index("date")
    for p in ["national", "religious"]:
        print(f"{p}: holiday days {t[f'is_{p}_holiday'].sum()}, "
              f"extended days {t[f'is_{p}_extended'].sum()}, bridge days {t[f'is_{p}_bridge_day'].sum()}")
    cols = ["is_religious_arife", "is_religious_holiday", "is_religious_extended",
            "is_religious_bridge_day", "religious_break_length"]
    print(t.loc[t["religious_break_length"] > 0, cols].head(12))
