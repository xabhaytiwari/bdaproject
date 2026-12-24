"""Download TLC yellow taxi files, zone lookup/shapes and NOAA daily weather."""
import urllib.request
import zipfile
from common import RAW, EXT, months

BASE = "https://d37ci6vzurychx.cloudfront.net"


def fetch(url, dest):
    if dest.exists():
        print("have", dest.name)
        return
    print("get ", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)  # a half-finished download is never mistaken for a full one


def main():
    ms = list(months())
    for y, m in ms:
        name = f"yellow_tripdata_{y}-{m:02d}.parquet"
        fetch(f"{BASE}/trip-data/{name}", RAW / name)
    fetch(f"{BASE}/misc/taxi_zone_lookup.csv", EXT / "taxi_zone_lookup.csv")
    try:
        fetch(f"{BASE}/misc/taxi_zones.zip", EXT / "taxi_zones.zip")
        zipfile.ZipFile(EXT / "taxi_zones.zip").extractall(EXT / "zones")
    except Exception as e:
        print("zone shapes skipped:", e)
    start, end = f"{ms[0][0]}-{ms[0][1]:02d}-01", f"{ms[-1][0]}-{ms[-1][1]:02d}-31"
    if ms[-1][1] in (4, 6, 9, 11):
        end = end[:-2] + "30"
    elif ms[-1][1] == 2:
        end = end[:-2] + "28"
    try:  # Central Park station
        fetch("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries"
              f"&stations=USW00094728&startDate={start}&endDate={end}"
              "&dataTypes=PRCP,SNOW,TMAX,TMIN&units=metric&format=csv",
              EXT / f"weather_{start}_{end}.csv")
    except Exception as e:
        print("weather skipped (RQ2 weather part is optional):", e)


if __name__ == "__main__":
    main()
