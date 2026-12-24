"""RQ4: tip percentage on card trips. Train on earlier dates, test on later ones."""
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, GBTRegressor
from pyspark.ml.stat import Correlation
from pyspark.sql import functions as F
from common import spark_session, clean_trips, save_table, save_fig
from s05_cluster import features

# total_amount and tip_amount are deliberately excluded: they would leak the answer
COLS = ["hour_sin", "hour_cos", "weekend", "month", "trip_distance", "duration_min", "fare_amount",
        "fare_per_mile", "airport", "passengers", "vendorid", "tolls", "surcharge", "cbd",
        "pu_Manhattan", "do_Manhattan", "pu_Queens", "do_Queens", "pu_Brooklyn", "do_Brooklyn"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1_000_000)
    a = ap.parse_args(argv)
    spark = spark_session()
    df = features(spark, clean_trips(spark).filter(F.col("payment_type") == 1))  # 1 = card
    df = (df.withColumn("tip_pct", F.col("tip_amount") / (F.col("total_amount") - F.col("tip_amount")) * 100)
          .filter(F.col("tip_pct").between(0, 100))
          .withColumn("passengers", F.coalesce("passenger_count", F.lit(1.0)))
          .withColumn("tolls", F.coalesce("tolls_amount", F.lit(0.0)))
          .withColumn("surcharge", F.coalesce("congestion_surcharge", F.lit(0.0)))
          .withColumn("cbd", F.coalesce("cbd_congestion_fee", F.lit(0.0))))

    for col in ["hour", "dow", "pu_boro"]:
        t = df.groupBy(col).agg(F.avg("tip_pct").alias("mean_tip_pct"),
                                F.count("*").alias("trips")).orderBy(col).toPandas()
        save_table(t, f"tip_by_{col}")
        plt.figure(figsize=(9, 4))
        plt.bar(t[col].astype(str), t.mean_tip_pct)
        plt.title(f"Mean tip % by {col} (card trips)"); plt.xticks(rotation=30); save_fig(f"tip_by_{col}")

    n = df.count()
    data = (df.sample(fraction=min(1.0, a.sample / n), seed=42)
            .select(*COLS, "tip_pct", F.unix_timestamp("tpep_pickup_datetime").alias("ts")).cache())

    names = COLS + ["tip_pct"]
    vec = VectorAssembler(inputCols=names, outputCol="v").transform(data)
    corr = Correlation.corr(vec, "v").head()[0].toArray()
    corr = pd.Series(np.nan_to_num(corr[-1][:-1]), index=COLS).sort_values(key=abs)
    save_table(corr.rename_axis("feature").reset_index(name="pearson_r"), "tip_correlations")
    plt.figure(figsize=(8, 6)); plt.barh(corr.index, corr.values)
    plt.title("Correlation with tip %"); save_fig("tip_correlations")

    cut = data.approxQuantile("ts", [0.8], 0.001)[0]
    train, test = data.filter(F.col("ts") <= cut), data.filter(F.col("ts") > cut)
    asm = VectorAssembler(inputCols=COLS, outputCol="features")
    mean = train.agg(F.avg("tip_pct")).first()[0]
    preds = {"baseline_mean": test.withColumn("prediction", F.lit(mean))}
    preds["linear_regression"] = Pipeline(stages=[asm, LinearRegression(
        labelCol="tip_pct", regParam=0.01)]).fit(train).transform(test)
    gbt = Pipeline(stages=[asm, GBTRegressor(labelCol="tip_pct", maxDepth=5, maxIter=40, seed=42)]).fit(train)
    preds["gbt"] = gbt.transform(test)
    res = [{"model": name, **{m: RegressionEvaluator(labelCol="tip_pct", metricName=m).evaluate(p)
                              for m in ("rmse", "r2", "mae")}} for name, p in preds.items()]
    save_table(pd.DataFrame(res), "tip_model_metrics")

    imp = pd.Series(gbt.stages[-1].featureImportances.toArray(), index=COLS).sort_values()
    save_table(imp.rename_axis("feature").reset_index(name="importance"), "tip_feature_importance")
    plt.figure(figsize=(8, 6)); plt.barh(imp.index, imp.values)
    plt.title("GBT feature importance"); save_fig("tip_feature_importance")


if __name__ == "__main__":
    main()
