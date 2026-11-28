# Databricks notebook source
# MAGIC %md ### One MLflow run per sleeve, judged by the same four-gate rule as quant_v4

# COMMAND ----------
import os, sys
sys.dont_write_bytecode = True  # stale .pyc on the Volume otherwise shadows pushed code
dbutils.widgets.text("landing", "/Volumes/lakehouse/hl/landing")
sys.path.insert(0, dbutils.widgets.get("landing") + "/code/src")  # serverless raises EIO reading bundle workspace files; Volumes read fine (scripts/push_code.sh)

dbutils.widgets.text("catalog", "lakehouse")
dbutils.widgets.text("schema", "hl")
os.environ["LAKEHOUSE_CATALOG"] = dbutils.widgets.get("catalog")
os.environ["LAKEHOUSE_SCHEMA"] = dbutils.widgets.get("schema")

# COMMAND ----------
from lakehouse import pipeline
for r in pipeline.gate_runs(spark):
    print(r)
