"""Local data for the agent: land the PII-filtered research chunks, build silver and gold if missing, write
gold_research_chunks to Delta, and snapshot the whitelisted gold tables into a read-only SQLite file."""
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lakehouse import config, io, pipeline  # noqa: E402
from lakehouse.agent import corpus  # noqa: E402

print("landed", corpus.land_chunks())
spark = io.get_spark("2g")
spark.sparkContext.setLogLevel("ERROR")
if not all(os.path.isdir(io.local_path(t)) for t in config.SQL_TABLES):
    print("silver", pipeline.silver(spark))
    print("gold", pipeline.gold(spark))
print(config.GOLD_CHUNKS, corpus.write_chunks(spark))

os.makedirs(os.path.dirname(config.AGENT_LOCAL_SQLITE), exist_ok=True)
if os.path.exists(config.AGENT_LOCAL_SQLITE):
    os.remove(config.AGENT_LOCAL_SQLITE)
con = sqlite3.connect(config.AGENT_LOCAL_SQLITE)
for t in config.SQL_TABLES:
    df = io.read_table(spark, t)
    cols = df.columns
    rows = [tuple(str(v) if hasattr(v, "isoformat") else v for v in r) for r in df.collect()]  # SQLite has no timestamps
    con.execute(f"CREATE TABLE {t} ({', '.join(cols)})")
    con.executemany(f"INSERT INTO {t} VALUES ({', '.join('?' * len(cols))})", rows)
    con.commit()
    print("sqlite", t, len(rows), "rows")
con.close()
spark.stop()
