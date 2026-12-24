"""RQ2: compare holidays and severe-weather days with ordinary days.
Optional: add data/external/events.csv (columns date,label) for major local events."""
import matplotlib.pyplot as plt
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from common import EXT, spark_session, clean_trips, save_table, save_fig


def main():
    spark = spark_session()
    d = clean_trips(spark).groupBy("date").count().toPandas()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").rename(columns={"count": "trips"})

    hol = USFederalHolidayCalendar().holidays(d.date.min(), d.date.max(), return_name=True)
    d["holiday"] = d.date.map(hol.to_dict())
    flags = {"holiday": d.holiday.notna()}

    files = sorted(EXT.glob("weather_*.csv"))
    if files:
        w = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("DATE")
        w["date"] = pd.to_datetime(w["DATE"])
        d = d.merge(w[["date", "PRCP", "SNOW", "TMAX", "TMIN"]], on="date", how="left")
        flags |= {"heavy_rain(>=25mm)": d.PRCP >= 25, "snow(>=25mm)": d.SNOW >= 25,
                  "hot(Tmax>=32C)": d.TMAX >= 32, "freezing(Tmax<=0C)": d.TMAX <= 0}
    if (EXT / "events.csv").exists():
        ev = pd.read_csv(EXT / "events.csv", parse_dates=["date"])
        for label, g in ev.groupby("label"):
            flags[label] = d.date.isin(g.date)

    special = pd.concat(flags.values(), axis=1).any(axis=1)
    # Baseline: median of ordinary days with the same year, month and weekday
    key = [d.date.dt.year, d.date.dt.month, d.date.dt.dayofweek]
    base = d.trips.where(~special).groupby(key).transform("median")
    d["pct_vs_typical"] = (d.trips / base - 1) * 100
    save_table(d, "daily_context")

    rows = [{"day_type": k, "n_days": int(v.sum()),
             "median_pct_change": d.pct_vs_typical[v].median(),
             "mean_pct_change": d.pct_vs_typical[v].mean()}
            for k, v in flags.items() if v.any()]
    if not rows:
        print("no special days in range")
        return
    res = pd.DataFrame(rows).sort_values("median_pct_change")
    save_table(res, "event_effects")
    plt.figure(figsize=(9, 4))
    plt.barh([f"{r.day_type} (n={r.n_days})" for r in res.itertuples()], res.median_pct_change)
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel("% change in trips vs typical day (median)"); save_fig("event_effects")


if __name__ == "__main__":
    main()
