"""Scalability study: data size, file format, partitioning, cores and shuffle partitions."""
import argparse
import json
import os
import shutil
import statistics
import time
import urllib.request
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F
from common import ROOT, CLEAN, spark_session, zones, save_table, save_fig

BENCH = ROOT / "data/bench"


def shuffle_bytes(spark):
    """Total shuffle bytes written so far, from the Spark UI REST API."""
    sc = spark.sparkContext
    time.sleep(1)  # let the UI catch up
    try:
        url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages"
        return sum(s["shuffleWriteBytes"] for s in json.load(urllib.request.urlopen(url, timeout=10)))
    except Exception:
        return float("nan")


def timed(fn, repeats):
    fn()  # warm-up, not counted
    out = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); out.append(time.perf_counter() - t)
    return statistics.median(out)


def jobs(spark, paths):
    df = spark.read.option("basePath", str(CLEAN)).parquet(*paths)

    def kmeans():
        x = VectorAssembler(inputCols=["trip_distance", "duration_min", "fare_amount", "hour"],
                            outputCol="features").transform(df.sample(0.1, seed=1)).select("features")
        KMeans(k=5, maxIter=10, seed=1).fit(x)

    return {
        "full_scan_agg": lambda: df.agg(F.sum("fare_amount"), F.avg("trip_distance")).collect(),
        "groupby_zone_hour": lambda: df.groupBy("pulocationid", "hour").count().collect(),
        "join_zone": lambda: df.join(zones(spark), df.pulocationid == F.col("LocationID"))
                               .groupBy("Borough").count().collect(),
        "kmeans_10pct": kmeans,
    }


def folder_mb(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args(argv)
    parts = sorted(CLEAN.glob("year=*/month=*"),
                   key=lambda p: (int(p.parent.name[5:]), int(p.name[6:])))
    paths = [str(p) for p in parts]
    if not paths:
        raise SystemExit("run s02_clean.py first")
    sizes = sorted({min(n, len(paths)) for n in (1, 6, len(paths))})
    rows = []

    # 1. data size
    spark = spark_session()
    for n in sizes:
        count = spark.read.parquet(*paths[:n]).count()
        for job, fn in jobs(spark, paths[:n]).items():
            rows.append({"experiment": "data_size", "level": n, "job": job, "rows": count,
                         "seconds": timed(fn, a.repeats)})
            print(rows[-1])

    # 2 and 3. format and partitioning, on up to 6 months so CSV stays manageable
    sub = spark.read.option("basePath", str(CLEAN)).parquet(*paths[:sizes[min(1, len(sizes) - 1)]])
    shutil.rmtree(BENCH, ignore_errors=True)
    sub.write.option("header", True).csv(str(BENCH / "csv"))
    sub.write.parquet(str(BENCH / "flat"))
    sub.write.partitionBy("year", "month").parquet(str(BENCH / "partitioned"))
    readers = {
        "csv": lambda: spark.read.schema(sub.schema).option("header", True).csv(str(BENCH / "csv")),
        "flat": lambda: spark.read.parquet(str(BENCH / "flat")),
        "partitioned": lambda: spark.read.parquet(str(BENCH / "partitioned")),
    }
    for name, label in [("csv", "csv"), ("flat", "parquet")]:
        rows.append({"experiment": "format", "level": label, "job": "read_agg",
                     "seconds": timed(lambda: readers[name]().agg(F.sum("fare_amount")).collect(), a.repeats),
                     "size_mb": folder_mb(BENCH / name)})
    first = sub.select("year", "month").orderBy("year", "month").first()
    for name in ("flat", "partitioned"):
        folder = BENCH / name
        if name == "partitioned":
            folder = folder / f"year={first.year}" / f"month={first.month}"
        fn = lambda: readers[name]().filter((F.col("year") == first.year)
                                            & (F.col("month") == first.month)).agg(F.sum("fare_amount")).collect()
        rows.append({"experiment": "partitioning", "level": name, "job": "one_month_query",
                     "seconds": timed(fn, a.repeats),
                     "files_scanned": len(list(folder.rglob("*.parquet")))})

    # 4. parallelism
    spark.stop()
    total = os.cpu_count()
    for c in sorted({min(x, total) for x in (1, 2, 4, total)}):
        spark = spark_session(cores=c)
        for job, fn in jobs(spark, paths[:sizes[min(1, len(sizes) - 1)]]).items():
            rows.append({"experiment": "cores", "level": c, "job": job, "seconds": timed(fn, a.repeats)})
            print(rows[-1])
        spark.stop()

    # 5. shuffle partitions (adaptive execution off, otherwise it overrides the setting)
    for n in (200, 16, 64):
        spark = spark_session(shuffle=n, adaptive=False)
        fn = jobs(spark, paths)["groupby_zone_hour"]
        secs = timed(fn, a.repeats)
        before = shuffle_bytes(spark); fn()
        rows.append({"experiment": "shuffle_partitions", "level": n, "job": "groupby_zone_hour",
                     "seconds": secs, "shuffle_mb": (shuffle_bytes(spark) - before) / 1e6})
        spark.stop()

    res = pd.DataFrame(rows)
    cores = res.experiment == "cores"
    base = res[cores & (res.level == 1)].set_index("job").seconds
    res.loc[cores, "speedup"] = res[cores].job.map(base) / res[cores].seconds
    res.loc[cores, "efficiency"] = res[cores].speedup / res[cores].level.astype(float)
    save_table(res, "benchmark")
    shutil.rmtree(BENCH, ignore_errors=True)

    for exp, y, x in [("data_size", "seconds", "rows"), ("cores", "speedup", "level")]:
        plt.figure(figsize=(8, 4))
        for job, g in res[res.experiment == exp].groupby("job"):
            plt.plot(g[x].astype(float), g[y], marker="o", label=job)
        if exp == "cores":
            lv = sorted(res[res.experiment == exp].level.astype(float).unique())
            plt.plot(lv, lv, "k--", label="ideal")
        plt.xlabel("rows" if x == "rows" else "cores"); plt.ylabel(y); plt.title(f"Benchmark: {exp}")
        plt.legend(); save_fig(f"bench_{exp}")
    for exp, cols in [("format", ["seconds", "size_mb"]), ("partitioning", ["seconds", "files_scanned"]),
                      ("shuffle_partitions", ["seconds", "shuffle_mb"])]:
        g = res[res.experiment == exp]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for axis, col in zip(ax, cols):
            axis.bar(g.level.astype(str), g[col]); axis.set_title(f"{exp}: {col}")
        save_fig(f"bench_{exp}")


if __name__ == "__main__":
    main()
