# Databricks notebook source
# MAGIC %md ### bronze layer (see src/lakehouse/pipeline.py)

# COMMAND ----------
import os, sys
sys.dont_write_bytecode = True  # stale .pyc on the Volume otherwise shadows pushed code
dbutils.widgets.text("landing", "/Volumes/lakehouse/hl/landing")
sys.path.insert(0, dbutils.widgets.get("landing") + "/code/src")  # serverless raises EIO reading bundle workspace files; Volumes read fine (scripts/push_code.sh)

dbutils.widgets.text("catalog", "lakehouse")
dbutils.widgets.text("schema", "hl")
dbutils.widgets.text("landing", "/Volumes/lakehouse/hl/landing")
os.environ["LAKEHOUSE_CATALOG"] = dbutils.widgets.get("catalog")
os.environ["LAKEHOUSE_SCHEMA"] = dbutils.widgets.get("schema")
os.environ["LAKEHOUSE_LANDING"] = dbutils.widgets.get("landing")

# COMMAND ----------
from lakehouse import pipeline
print(pipeline.bronze(spark))
