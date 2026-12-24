"""Run the whole pipeline. Each step is a separate process so Spark memory is released.
Usage: python run_all.py            (everything)
       python run_all.py 3 4        (only steps 3 and 4)"""
import subprocess
import sys
from pathlib import Path

STEPS = ["s01_download", "s02_clean", "s03_eda", "s04_events", "s05_cluster", "s06_tips", "s07_benchmark"]
pick = [int(x) for x in sys.argv[1:]] or range(1, 8)
for i in pick:
    print(f"\n######## {STEPS[i - 1]}", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).parent / "src" / f"{STEPS[i - 1]}.py")], check=True)
