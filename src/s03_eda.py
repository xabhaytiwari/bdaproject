"""RQ1: demand patterns, distributions and zone maps."""
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from common import EXT, spark_session, clean_trips, zones, save_table, save_fig

DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


def bar(pdf, x, y, title, name, labels=None):
    plt.figure(figsize=(9, 4))
    plt.bar(labels if labels is not None else pdf[x].astype(str), pdf[y])
    plt.title(title); plt.ylabel(y)
    save_fig(name)


def main():
    spark = spark_session()
    df = clean_trips(spark)

    def agg(*cols):
        return df.groupBy(*cols).count().orderBy(*cols).toPandas()

    hourly = agg("hour"); save_table(hourly, "trips_by_hour")
    bar(hourly, "hour", "count", "Trips by pickup hour", "trips_by_hour")

    daily = agg("date"); save_table(daily, "trips_by_day")
    daily["date"] = pd.to_datetime(daily["date"])
    plt.figure(figsize=(11, 4))
    plt.plot(daily.date, daily["count"], lw=0.6, label="daily")
    plt.plot(daily.date, daily["count"].rolling(7, center=True).mean(), label="7-day mean")
    plt.title("Daily trips"); plt.legend(); save_fig("trips_daily")

    weekday = daily.groupby((daily.date.dt.dayofweek + 1) % 7)["count"].mean().reset_index()
    weekday.columns = ["dow", "mean_daily_trips"]
    bar(weekday, "dow", "mean_daily_trips", "Average trips per weekday", "trips_by_weekday",
        [DAYS[i] for i in weekday.dow])

    month = daily.groupby(daily.date.dt.month)["count"].mean().reset_index()
    month.columns = ["month", "mean_daily_trips"]
    bar(month, "month", "mean_daily_trips", "Average daily trips by month (seasonality)",
        "trips_by_month")

    heat = df.groupBy("dow", "hour").count().toPandas().pivot(index="dow", columns="hour", values="count")
    plt.figure(figsize=(11, 4))
    plt.imshow(heat, aspect="auto"); plt.colorbar(label="trips")
    plt.yticks(range(len(heat.index)), [DAYS[i - 1] for i in heat.index])
    plt.xticks(range(len(heat.columns)), heat.columns)
    plt.title("Trips by weekday and hour"); save_fig("heatmap_weekday_hour")

    z = zones(spark)
    by_zone = (df.groupBy(F.col("pulocationid").alias("LocationID")).count()
               .join(z, "LocationID", "left").orderBy(F.desc("count")).toPandas())
    save_table(by_zone, "trips_by_zone")
    bar(by_zone.groupby("Borough", as_index=False)["count"].sum().sort_values("count", ascending=False),
        "Borough", "count", "Trips by pickup borough", "trips_by_borough")
    top = by_zone.head(15).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top.Zone, top["count"]); plt.title("Top 15 pickup zones"); save_fig("top_zones")

    for col, hi in [("trip_distance", 25), ("fare_amount", 100), ("tip_amount", 25), ("duration_min", 90)]:
        width = hi / 50
        h = (df.filter(F.col(col) < hi).groupBy((F.floor(F.col(col) / width) * width).alias("bin"))
             .count().orderBy("bin").toPandas())
        plt.figure(figsize=(8, 4))
        plt.bar(h.bin, h["count"], width=width, align="edge")
        plt.title(f"Distribution of {col} (below {hi})" + (" - card and cash" if col == "tip_amount" else ""))
        plt.xlabel(col); plt.ylabel("trips"); save_fig(f"dist_{col}")

    try:
        import geopandas as gpd
        shp = next((EXT / "zones").rglob("*.shp"))
        g = gpd.read_file(shp).merge(by_zone[["LocationID", "count"]], on="LocationID", how="left")
        from matplotlib.colors import LogNorm
        ax = g.fillna({"count": 1}).plot(column="count", norm=LogNorm(), legend=True, figsize=(8, 8))
        ax.set_axis_off(); ax.set_title("Pickups by zone (log scale)"); save_fig("map_pickups")
    except Exception as e:
        print("map skipped:", e)


if __name__ == "__main__":
    main()
