"""One place for names. Unity Catalog three-level names are catalog.schema.table.

On Databricks the bundle passes catalog/schema/landing as job parameters. Locally the same
tables become Delta folders under data/delta so the identical code path runs on a laptop.
"""
import os

CATALOG = os.environ.get("LAKEHOUSE_CATALOG", "lakehouse")
SCHEMA = os.environ.get("LAKEHOUSE_SCHEMA", "hl")
LANDING = os.environ.get("LAKEHOUSE_LANDING", "data/landing")  # a UC Volume path on Databricks
LOCAL_DELTA = os.environ.get("LAKEHOUSE_LOCAL_DELTA", "data/delta")

BRONZE_CANDLES = "bronze_candles"
BRONZE_TRADES = "bronze_trades"
BRONZE_AUDIT = "bronze_audit"
SILVER_CANDLES = "silver_candles"
SILVER_TRADES = "silver_trades"
GOLD_FEATURES = "gold_candle_features"
GOLD_OUTCOMES = "gold_trade_outcomes"

HL_INFO_URL = "https://api.hyperliquid.xyz/info"

# Research analyst agent (src/lakehouse/agent). Host and token are never read here: the Databricks
# SDK and databricks-langchain pick up DATABRICKS_HOST / DATABRICKS_TOKEN from the environment.
GOLD_CHUNKS = "gold_research_chunks"
SQL_TABLES = (GOLD_OUTCOMES, GOLD_FEATURES)  # the only tables the agent's SQL tool may read

_QV4 = os.path.expanduser("~/Developer/quant_master/quant_v4")
RESEARCH_ROOTS = os.environ.get(
    "LAKEHOUSE_RESEARCH_ROOTS",
    os.pathsep.join([os.path.expanduser("~/.codex/worktrees/dbdd/quant_v4/research"), f"{_QV4}/research",
                     f"{_QV4}/.claude/worktrees/*/research"]),
).split(os.pathsep)
RESEARCH_CHUNKS_FILE = "research_chunks.jsonl"  # landed next to the other JSONL files
AGENT_LOCAL_SQLITE = os.environ.get("LAKEHOUSE_AGENT_SQLITE", "data/agent/gold.sqlite")
AGENT_MLFLOW_URI = os.environ.get("LAKEHOUSE_AGENT_MLFLOW_URI", "file:./data/mlruns")

AGENT_BACKEND = os.environ.get("AGENT_BACKEND", "local")  # local | databricks
LLM_ENDPOINT = os.environ.get("AGENT_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
VS_ENDPOINT = os.environ.get("AGENT_VS_ENDPOINT", "lakehouse-vs")
VS_INDEX = os.environ.get("AGENT_VS_INDEX", f"{CATALOG}.{SCHEMA}.gold_research_chunks_index")
EMBEDDING_ENDPOINT = os.environ.get("AGENT_EMBEDDING_ENDPOINT", "databricks-gte-large-en")
SQL_WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")
# USD per 1M tokens. Placeholders: set them from your workspace's Foundation Model API price list.
PRICE_IN_PER_M = float(os.environ.get("AGENT_PRICE_IN_PER_M", "0.50"))
PRICE_OUT_PER_M = float(os.environ.get("AGENT_PRICE_OUT_PER_M", "1.50"))
# MLflow 3 refuses the file store unless asked; local runs use it on purpose (no server, no sqlalchemy).
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
