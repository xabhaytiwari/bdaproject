"""Harmonise the schema, apply cleaning rules, log rows removed, write partitioned Parquet."""
from functools import reduce
import pandas as pd
from pyspark.sql import functions as F
from common import RAW, CLEAN, months, spark_session, save_table

SCHEMA = {
    "vendorid": "int", "tpep_pickup_datetime": "timestamp", "tpep_dropoff_datetime": "timestamp",
    "passenger_count": "double", "trip_distance": "double", "ratecodeid": "double",
    "pulocationid": "int", "dolocationid": "int", "payment_type": "int",
    "fare_amount": "double", "extra": "double", "mta_tax": "double", "tip_amount": "double",
    "tolls_amount": "double", "improvement_surcharge": "double", "total_amount": "double",
    "congestion_surcharge": "double", "airport_fee": "double", "cbd_congestion_fee": "double",
}


def harmonise(df):
    have = {c.lower(): c for c in df.columns}  # handles Airport_fee vs airport_fee
    return df.select([
        (F.col(have[c]) if c in have else F.lit(None)).cast(t).alias(c)
        for c, t in SCHEMA.items()])


def rules(y, m):
    """Ordered rules: a bad row is counted under the first rule it breaks."""
    pu = F.col("tpep_pickup_datetime")
    mins = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp(pu)) / 60
    return {
        "missing_key_field": pu.isNull() | F.col("tpep_dropoff_datetime").isNull()
                             | F.col("trip_distance").isNull() | F.col("fare_amount").isNull(),
        "pickup_outside_file_month": (F.year(pu) != y) | (F.month(pu) != m),
        "bad_duration(<1min or >3h)": (mins < 1) | (mins > 180),
        "bad_distance(<=0 or >100mi)": (F.col("trip_distance") <= 0) | (F.col("trip_distance") > 100),
        "bad_fare(<=0 or >500)": (F.col("fare_amount") <= 0) | (F.col("fare_amount") > 500),
        "bad_total_or_tip": (F.col("total_amount") <= 0) | (F.col("tip_amount") < 0),
        "implausible_speed(>80mph)": F.col("trip_distance") / (mins / 60) > 80,
    }


def main():
    spark = spark_session()
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    log = []
    for y, m in months():
        path = RAW / f"yellow_tripdata_{y}-{m:02d}.parquet"
        if not path.exists():
            print("missing, skipped:", path.name)
            continue
        df = harmonise(spark.read.parquet(str(path)))
        reason = reduce(lambda acc, kv: acc.when(F.coalesce(kv[1], F.lit(False)), kv[0]),
                        rules(y, m).items(), F)
        df = df.withColumn("reason", reason)
        counts = {r["reason"] or "kept": r["count"] for r in df.groupBy("reason").count().collect()}
        log.append({"month": f"{y}-{m:02d}", "rows_in": sum(counts.values()),
                    **{k: counts.get(k, 0) for k in [*rules(y, m), "kept"]}})
        pu, do = "tpep_pickup_datetime", "tpep_dropoff_datetime"
        good = (df.filter(F.col("reason").isNull()).drop("reason")
                .withColumn("year", F.year(pu)).withColumn("month", F.month(pu))
                .withColumn("date", F.to_date(pu)).withColumn("hour", F.hour(pu))
                .withColumn("dow", F.dayofweek(pu))  # 1 = Sunday
                .withColumn("duration_min", (F.unix_timestamp(do) - F.unix_timestamp(pu)) / 60))
        (good.repartition(4).write.mode("overwrite")
             .partitionBy("year", "month").parquet(str(CLEAN)))
        print(f"{y}-{m:02d}: kept {counts.get('kept', 0):,}")
    save_table(pd.DataFrame(log), "data_quality_log")


if __name__ == "__main__":
    main()
