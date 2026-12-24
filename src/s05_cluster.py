"""RQ3: k-means trip types. k is chosen on a sample, then applied to all trips."""
import argparse
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.sql import functions as F
from common import AIRPORT_ZONES, spark_session, clean_trips, zones, save_table, save_fig

BOROUGHS = ["Manhattan", "Queens", "Brooklyn"]


def features(spark, df):
    z = zones(spark)
    for side in ("pu", "do"):
        lk = z.select(F.col("LocationID").alias(f"{side}locationid"), F.col("Borough").alias(f"{side}_boro"))
        df = df.join(F.broadcast(lk), f"{side}locationid", "left")
        for b in BOROUGHS:
            df = df.withColumn(f"{side}_{b}", F.coalesce((F.col(f"{side}_boro") == b).cast("int"), F.lit(0)))
    angle = F.col("hour") * (2 * math.pi / 24)
    return (df.withColumn("hour_sin", F.sin(angle)).withColumn("hour_cos", F.cos(angle))
            .withColumn("log_dist", F.log1p("trip_distance"))
            .withColumn("log_dur", F.log1p("duration_min"))
            .withColumn("fare_per_mile", F.least(F.col("fare_amount") / F.col("trip_distance"), F.lit(30.0)))
            .withColumn("airport", (F.col("pulocationid").isin(AIRPORT_ZONES)
                                    | F.col("dolocationid").isin(AIRPORT_ZONES)).cast("int"))
            .withColumn("weekend", F.col("dow").isin(1, 7).cast("int")))


COLS = ["hour_sin", "hour_cos", "log_dist", "log_dur", "fare_per_mile", "airport", "weekend"] + [
    f"{s}_{b}" for s in ("pu", "do") for b in BOROUGHS]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=500_000)
    ap.add_argument("--k", type=int, help="force k after looking at the plot")
    a = ap.parse_args(argv)
    spark = spark_session()
    full = features(spark, clean_trips(spark))
    n = full.count()
    samp = full.sample(fraction=min(1.0, a.sample / n), seed=42).select(COLS).cache()

    prep = Pipeline(stages=[VectorAssembler(inputCols=COLS, outputCol="raw"),
                            StandardScaler(inputCol="raw", outputCol="features", withMean=True)]).fit(samp)
    s = prep.transform(samp).cache()
    ev = ClusteringEvaluator()
    scores, models = [], {}
    for k in range(3, 9):
        models[k] = KMeans(k=k, seed=42, maxIter=30).fit(s)
        scores.append({"k": k, "silhouette": ev.evaluate(models[k].transform(s)),
                       "inertia": models[k].summary.trainingCost})
    scores = pd.DataFrame(scores); save_table(scores, "kmeans_k_selection")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for x, col in zip(ax, ["silhouette", "inertia"]):
        x.plot(scores.k, scores[col], marker="o"); x.set_title(col); x.set_xlabel("k")
    save_fig("kmeans_k_selection")

    k = a.k or int(scores.loc[scores.silhouette.idxmax(), "k"])
    model = models.get(k) or KMeans(k=k, seed=42, maxIter=30).fit(s)
    pred = model.transform(prep.transform(full))
    show = ["trip_distance", "duration_min", "fare_amount", "fare_per_mile", "airport", "weekend",
            "pu_Manhattan", "do_Manhattan"]
    prof = (pred.groupBy("prediction").agg(F.count("*").alias("trips"),
            *[F.avg(c).alias(c) for c in show]).orderBy("prediction").toPandas())
    prof["share_pct"] = prof.trips / prof.trips.sum() * 100
    save_table(prof, "cluster_profiles")

    m = prof[show]
    norm = (m - m.mean()) / m.std().replace(0, 1)
    plt.figure(figsize=(10, 0.6 * k + 2))
    plt.imshow(norm, aspect="auto", cmap="coolwarm")
    for i in range(len(m)):
        for j in range(len(show)):
            plt.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.xticks(range(len(show)), show, rotation=30, ha="right")
    plt.yticks(range(len(m)), [f"C{r.prediction} ({r.share_pct:.1f}%)" for r in prof.itertuples()])
    plt.title("Cluster profiles (colour = relative, number = actual mean)"); save_fig("cluster_profiles")

    hrs = pred.groupBy("prediction", "hour").count().toPandas().pivot(
        index="hour", columns="prediction", values="count").fillna(0)
    (hrs / hrs.sum()).plot(figsize=(9, 4), title="Pickup hour within each cluster")
    plt.ylabel("share of cluster"); save_fig("cluster_hours")


if __name__ == "__main__":
    main()
