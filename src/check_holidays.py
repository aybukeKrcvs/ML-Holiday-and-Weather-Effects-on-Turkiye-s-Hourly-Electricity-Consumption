"""Check the holiday table against the consumption data.

1. One plot per religious holiday: daily consumption from 10 days before to 10 days after,
   with official days, arife and the extended break shaded. A correct table shows the
   drop exactly inside the shaded area.
2. A table of national holidays: how much lower is consumption on each of them?
3. A list of weekdays with unusually low consumption that are NOT marked as a day off.
   These are candidates for a missing bridge day, a wrong date or a special event
   (COVID lockdown, earthquake, ...).

Usage:
    python check_holidays.py          # TRAINING YEARS ONLY (2018-2023): use this output to
                                      # decide which features to add
    python check_holidays.py --all    # all years incl. validation and test: only for checking
                                      # the holiday table and for descriptive EDA figures.
                                      # Never choose features from this output (data snooping).
Outputs go to results/eda/holidays/train_only/ or results/eda/holidays/all_years/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sys

from config import RAW_DIR, ROOT, TRAIN_END
from holiday_calendar import build_holiday_table, load_national, load_religious

ALL_YEARS = "--all" in sys.argv
OUT = ROOT / "results" / "eda" / "holidays" / ("all_years" if ALL_YEARS else "train_only")


def daily_consumption() -> pd.Series:
    df = pd.read_csv(RAW_DIR / "epias_realtime_consumption.csv", parse_dates=["datetime"])
    daily = df.set_index("datetime")["realtime_consumption"].resample("D").sum() / 1000
    if not ALL_YEARS:
        daily = daily.loc[:TRAIN_END]
    return daily.rename("GWh")


def plot_each_holiday(daily: pd.Series, table: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = table.set_index("date")
    for _, h in load_religious().iterrows():
        a = h["start_date"] - pd.Timedelta(days=10)
        b = h["end_date"] + pd.Timedelta(days=10)
        d = daily.loc[a:b]
        if d.empty:  # holiday outside the analysed years
            continue
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(d.index + pd.Timedelta(hours=12), d.values,  # point in the middle of its day
                marker="o", ms=3, color="#1f3864")
        for day, row in t.loc[a:b].iterrows():
            if row["is_religious_extended"]:
                ax.axvspan(day, day + pd.Timedelta(days=1), color="#f4b183", alpha=0.35, lw=0)
            if row["is_religious_holiday"]:
                ax.axvspan(day, day + pd.Timedelta(days=1), color="#c00000", alpha=0.25, lw=0)
            if row["is_religious_arife"]:
                ax.axvspan(day, day + pd.Timedelta(days=1), color="#7030a0", alpha=0.25, lw=0)
        ax.set_title(f"{h['holiday'].title()} Bayramı {h['start_date']:%Y}  "
                     "(red: holiday, purple: arife, orange: extended break)", fontsize=9)
        ax.set_ylabel("Daily consumption (GWh)")
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(OUT / f"{h['start_date']:%Y}_{h['holiday']}.png", dpi=120)
        plt.close(fig)
    print(f"plots saved to {OUT}")


def typical_ratio(daily: pd.Series) -> pd.Series:
    """Consumption of a day divided by the median of the same weekday in the surrounding
    5 weeks. 1.00 = a normal day, 0.80 = 20 % below normal."""
    return daily / daily.groupby(daily.index.day_of_week).transform(
        lambda s: s.rolling(5, center=True, min_periods=3).median())


def arife_summary(daily: pd.Series, table: pd.DataFrame) -> None:
    """Arife days are half days off, so they are not in is_day_off. Report them apart."""
    t = table.set_index("date").reindex(daily.index)
    r = typical_ratio(daily)
    weekday = daily.index.day_of_week < 5
    for kind in ["religious", "national"]:
        m = weekday & (t[f"is_{kind}_arife"] == 1) & (t["is_day_off"] == 0)
        if m.any():
            print(f"{kind} arife on working weekdays: n={m.sum()}, "
                  f"mean ratio {r[m].mean():.2f} (min {r[m].min():.2f}, max {r[m].max():.2f})")


def unexplained_low_days(daily: pd.Series, table: pd.DataFrame, n: int = 10) -> None:
    """Weekdays with a big drop that the table does not explain (not a day off, not arife).
    Candidates for a missing admin-leave day, a wrong date or a special event."""
    t = table.set_index("date").reindex(daily.index)
    r = typical_ratio(daily)
    mask = ((daily.index.day_of_week < 5) & (t["is_day_off"] == 0)
            & (t["is_religious_arife"] == 0) & (t["is_national_arife"] == 0))
    low = r[mask].nsmallest(n)
    print(f"\n{n} weekdays with the largest unexplained drop (consumption / typical):")
    for day, v in low.items():
        note = "post-religious week" if t.loc[day, "post_religious_week"] else ""
        print(f"  {day:%Y-%m-%d %a}  {v:.2f}  {note}")


def national_summary(daily: pd.Series, table: pd.DataFrame) -> None:
    """For each national holiday on a weekday: consumption relative to a normal same
    weekday. Shows which national holidays really reduce demand."""
    ratio = typical_ratio(daily)
    nat = load_national()
    nat["ratio"] = [ratio.get(d) for d in nat["date"]]
    nat["weekday"] = nat["date"].dt.day_of_week < 5
    summary = (nat[nat["weekday"]].groupby("holiday")["ratio"]
               .agg(["count", "mean", "min", "max"]).sort_values("mean"))
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "national_holiday_effect.csv")
    print("\nNational holidays on weekdays, consumption / typical same weekday:")
    print(summary.round(2).to_string())


def event_comparison_table(daily: pd.Series, table: pd.DataFrame) -> pd.DataFrame:
    """Compare every kind of special day with ONE method and ALL its occurrences:
    consumption / typical same weekday. Weekend days are compared with typical weekends."""
    t = table.set_index("date").reindex(daily.index)
    r = typical_ratio(daily)
    wd = pd.Series(daily.index.day_of_week < 5, index=daily.index)
    dec31 = pd.Series((daily.index.month == 12) & (daily.index.day == 31), index=daily.index)

    # Unofficial gap days: if a religious break ends Mon-Thu, the weekdays between its end
    # and the next weekend are "squeezed" working days that many people take off.
    gap = pd.Series(False, index=daily.index)
    in_break = t["religious_break_length"] > 0
    break_ends = daily.index[in_break & ~in_break.shift(-1, fill_value=False)]
    for end in break_ends:
        if end.day_of_week <= 3:
            days = pd.date_range(end + pd.Timedelta(days=1),
                                 end + pd.Timedelta(days=4 - end.day_of_week))
            gap[gap.index.isin(days)] = True

    groups = {
        "religious holiday, day 1": t["religious_day_index"] == 1,
        "religious holiday, day 2": t["religious_day_index"] == 2,
        "religious holiday, day 3": t["religious_day_index"] == 3,
        "religious holiday, day 4 (Kurban)": t["religious_day_index"] == 4,
        "religious bridge day": t["is_religious_bridge_day"] == 1,
        "religious arife (working weekday)": (t["is_religious_arife"] == 1) & (t["is_day_off"] == 0) & wd,
        "weekend inside religious break": (t["is_religious_extended"] == 1) & ~wd,
        "post-break gap weekday (unofficial)": gap & (t["is_day_off"] == 0),
        "national holiday (weekday)": (t["is_national_holiday"] == 1) & wd & (t["is_religious_holiday"] == 0),
        "national arife, 28 October (weekday)": (t["is_national_arife"] == 1) & wd & (t["is_day_off"] == 0),
        "31 December (weekday, unofficial)": dec31 & wd,
    }
    rows = []
    for name, m in groups.items():
        v = r[m.fillna(False)].dropna()
        if len(v):
            rows.append({"day type": name, "n": len(v), "mean": v.mean(),
                         "min": v.min(), "max": v.max()})
    return pd.DataFrame(rows).sort_values("mean").set_index("day type")


def event_comparison(daily: pd.Series, table: pd.DataFrame) -> None:
    out = event_comparison_table(daily, table)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "day_type_comparison.csv")
    print("\nAll special day types, consumption / typical same weekday (1.00 = normal):")
    print(out.round(2).to_string())


def main() -> None:
    print(f"=== {'ALL YEARS (descriptive only, do not select features from this)' if ALL_YEARS else 'TRAINING YEARS ONLY (2018-2023)'} ===")
    daily = daily_consumption()
    table = build_holiday_table()
    plot_each_holiday(daily, table)
    national_summary(daily, table)
    event_comparison(daily, table)
    print()
    arife_summary(daily, table)
    unexplained_low_days(daily, table)


if __name__ == "__main__":
    main()
