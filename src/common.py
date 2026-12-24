"""Shared settings and helpers. Edit START/END here to change the date range."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession

ROOT = Path(os.environ.get("BDA_ROOT", Path(__file__).resolve().parents[1]))
RAW, CLEAN, EXT = ROOT / "data/raw", ROOT / "data/clean", ROOT / "data/external"
FIGS, TABLES = ROOT / "outputs/figures", ROOT / "outputs/tables"
for d in (RAW, CLEAN, EXT, FIGS, TABLES):
    d.mkdir(parents=True, exist_ok=True)

START = os.environ.get("BDA_START", "2023-01")
END = os.environ.get("BDA_END", "2025-12")
AIRPORT_ZONES = [1, 132, 138]  # Newark, JFK, LaGuardia


def months():
    y, m = map(int, START.split("-"))
    ey, em = map(int, END.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def spark_session(cores="*", shuffle=64, adaptive=True):
    mem = os.environ.get("BDA_DRIVER_MEM", "8g")
    s = (SparkSession.builder.appName("nyc-taxi-bda")
         .master(f"local[{cores}]")
         .config("spark.driver.memory", mem)
         .config("spark.sql.shuffle.partitions", shuffle)
         .config("spark.sql.adaptive.enabled", str(adaptive).lower())
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.parquet.inferTimestampNTZ.enabled", "false")
         .config("spark.sql.ansi.enabled", "false")
         .getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    return s


def clean_trips(spark):
    return spark.read.parquet(str(CLEAN))


def zones(spark):
    return spark.read.csv(str(EXT / "taxi_zone_lookup.csv"), header=True, inferSchema=True)


def save_table(pdf, name):
    pdf.to_csv(TABLES / f"{name}.csv", index=False)
    print(f"\n== {name} ==\n{pdf.head(12).to_string(index=False)}")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close("all")
