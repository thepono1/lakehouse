# Databricks notebook source
# MAGIC %md Checks the landing Volume has the files the bronze job needs. Fails loudly instead of reading nothing.

# COMMAND ----------
dbutils.widgets.text("landing", "/Volumes/lakehouse/hl/landing")
landing = dbutils.widgets.get("landing")
names = {f.name for f in dbutils.fs.ls(landing)}
need = {"trades.jsonl", "audit.jsonl", "candles_4h.jsonl", "candles_1d.jsonl"}
missing = need - names
assert not missing, f"missing in {landing}: {missing}. Upload with `databricks fs cp` (see LEARNING.md)."
