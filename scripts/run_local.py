"""Run bronze -> silver -> gold -> MLflow gates locally on the small sample. Prints row counts and verdicts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lakehouse import io, pipeline  # noqa: E402

spark = io.get_spark("2g")
spark.sparkContext.setLogLevel("ERROR")
print("bronze", pipeline.bronze(spark))
print("silver", pipeline.silver(spark))
print("gold", pipeline.gold(spark))
for r in pipeline.gate_runs(spark):
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
spark.stop()
