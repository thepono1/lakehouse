# Databricks notebook source
# MAGIC %md ### Research analyst agent: chunks to Delta, Vector Search index, MLflow eval, optional Agent Framework deploy
# MAGIC Code: `src/lakehouse/agent/`. Upload `data/landing/research_chunks.jsonl` (made by `scripts/build_agent_local.py`,
# MAGIC PII-filtered before it leaves the laptop) to the landing Volume first. NOT yet run on a real workspace.

# COMMAND ----------
import os, sys
sys.dont_write_bytecode = True  # stale .pyc on the Volume otherwise shadows pushed code
dbutils.widgets.text("landing", "/Volumes/lakehouse/hl/landing")
sys.path.insert(0, dbutils.widgets.get("landing") + "/code/src")  # serverless raises EIO reading bundle workspace files; Volumes read fine (scripts/push_code.sh)
sys.path.insert(0, dbutils.widgets.get("landing") + "/code/scripts")

for k, v in {"catalog": "lakehouse", "schema": "hl", "landing": "/Volumes/lakehouse/hl/landing",
             "llm_endpoint": "databricks-meta-llama-3-3-70b-instruct", "vs_endpoint": "lakehouse-vs",
             "warehouse_id": "", "deploy": "false"}.items():
    dbutils.widgets.text(k, v)
w = dbutils.widgets.get
os.environ.update({
    "LAKEHOUSE_CATALOG": w("catalog"), "LAKEHOUSE_SCHEMA": w("schema"), "LAKEHOUSE_LANDING": w("landing"),
    "AGENT_BACKEND": "databricks", "AGENT_LLM_ENDPOINT": w("llm_endpoint"), "AGENT_VS_ENDPOINT": w("vs_endpoint"),
    "AGENT_VS_INDEX": f"{w('catalog')}.{w('schema')}.gold_research_chunks_index",
    "DATABRICKS_WAREHOUSE_ID": w("warehouse_id"),
})

# COMMAND ----------
from lakehouse.agent import corpus, vector_search
print("gold_research_chunks rows", corpus.write_chunks(spark))
print(vector_search.ensure_index())

# COMMAND ----------
# MAGIC %md Eval: the same 20 questions as the local run, now against ChatDatabricks + Vector Search + the SQL warehouse.

# COMMAND ----------
import eval_agent
out = eval_agent.main(os.path.abspath("../eval/agent_questions.jsonl"))
print(out["metrics"], out["model_uri"])

# COMMAND ----------
# MAGIC %md Register to Unity Catalog and deploy with the Agent Framework (review app + serving endpoint). Off by default.

# COMMAND ----------
if w("deploy") == "true":
    import mlflow
    from databricks import agents
    mlflow.set_registry_uri("databricks-uc")
    uc_name = f"{w('catalog')}.{w('schema')}.research_agent"
    v = mlflow.register_model(out["model_uri"], uc_name)
    agents.deploy(uc_name, v.version, environment_vars={
        k: os.environ[k] for k in ("LAKEHOUSE_CATALOG", "LAKEHOUSE_SCHEMA", "AGENT_BACKEND", "AGENT_LLM_ENDPOINT",
                                   "AGENT_VS_ENDPOINT", "AGENT_VS_INDEX", "DATABRICKS_WAREHOUSE_ID")})
