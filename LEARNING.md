# Lakehouse learning map

Hyperliquid public candles plus the HL bot's own trade and audit logs, as a medallion lakehouse (Delta) with MLflow gate runs. Runs locally on a small sample and deploys as a Databricks Asset Bundle. No Sharadar data (licence).

## Layout

| Layer | Table (catalog.schema.table) | What it is |
|---|---|---|
| landing | Volume `lakehouse.hl.landing` | JSONL files from `scripts/land.py` |
| bronze | `bronze_candles`, `bronze_trades`, `bronze_audit` | raw as landed plus lineage columns |
| silver | `silver_candles`, `silver_trades` | typed, deduped, pre-launch padding bars dropped, closed real trades only |
| gold | `gold_candle_features`, `gold_trade_outcomes` | returns, ATR(14), volume z-score; each trade joined to the last completed bar before entry |
| MLflow | experiment `/Shared/lakehouse-hl-gates` | one run per sleeve plus pooled, judged by alpha_t, DSR, net Sharpe, n |

Code: `src/lakehouse/transforms.py` (pure PySpark), `pipeline.py` (stages), `gate.py` (the quant_v4 gate mirrored), notebooks in `notebooks/`, job in `resources/jobs.yml`.

## Exam topics covered (Databricks Generative AI Engineer Associate)

The medallion pipeline covers the platform half. The research analyst agent (`src/lakehouse/agent/`) covers the LLM half
in code, and its Databricks backend has run on a Free Edition workspace (20-question eval logged to MLflow).

| Exam area | Where it shows up here |
|---|---|
| Data preparation for LLM apps (extraction, cleaning, chunking, writing to Delta) | bronze to silver cleaning, padding-bar drop, typed Delta tables, as-of join |
| Governance and Unity Catalog (three-level names, volumes, permissions) | `resources/unity_catalog.yml`, `catalog.schema.table` in `io.py`, UC Volume as landing zone |
| Application development and deployment (jobs, bundles, serverless) | `databricks.yml`, `resources/jobs.yml`, notebook tasks with parameters |
| Evaluation and monitoring (MLflow tracking, metrics, artifacts, run comparison) | `pipeline.gate_runs`: params, metrics, verdict tag, artifacts per run |
| Data preparation for RAG (extraction, PII filtering, chunking, Delta source table) | `agent/corpus.py`: write-ups to `gold_research_chunks`, documents with emails, phones, keys dropped and counted |
| Assembling and serving (Foundation Model APIs, LangChain, LangGraph) | `agent/graph.py`: StateGraph route, retrieve, query_numbers, answer, check; `agent/backends.py` ChatDatabricks |
| Vector Search | `agent/vector_search.py`: endpoint plus Delta Sync index with managed embeddings (CDF on the source table) |
| Agent Framework (models-from-code, auth resources, UC registration, `agents.deploy`) | `agent/model.py`, `scripts/eval_agent.py`, last cell of `notebooks/05_agent.py` |
| Guardrails | read-only SQL guard over two whitelisted tables (`agent/tools.py`); deterministic number check that refuses unsupported answers |
| Evaluation and tracing (MLflow 3 traces, custom metrics, logged model) | `scripts/eval_agent.py` over `eval/agent_questions.jsonl`: doc recall@5, number-support rate, cost per query |

## Deploy once a Databricks Free Edition workspace exists

Jordan signs up at databricks.com (Free Edition, no card). Then:

```bash
brew tap databricks/tap && brew install databricks     # CLI is not installed yet
databricks auth login --host https://<workspace>.cloud.databricks.com
cd ~/Developer/lakehouse
databricks bundle validate -t dev
databricks bundle deploy -t dev                        # creates schema, volume, job
.venv/bin/python scripts/land.py                       # refresh the landing files if wanted
for f in data/landing/*.jsonl; do databricks fs cp "$f" dbfs:/Volumes/lakehouse/hl/landing/ --overwrite; done
databricks bundle run hl_medallion -t dev
```

Free Edition notes:
- Compute is serverless only, and outbound internet from compute is restricted, which is why ingestion lands files first instead of calling the HL API inside a job.
- You may not be able to create a new catalog. If `bundle deploy` refuses, run `databricks catalogs list` and deploy with `-var catalog=<existing catalog>`; the schema and volume are created inside it.
- Check current Free Edition limits when you sign up; they change.

## Research analyst agent

A LangGraph agent that answers questions about the quant_v4 research write-ups (KILLED, VERDICT, RESULT, AUDIT
markdown) and the gold trade tables, with citations. Flow: `route` (code: docs, numbers or both) -> `retrieve` ->
`query_numbers` (model writes SQL, guard allows one SELECT over `gold_trade_outcomes` and `gold_candle_features`) ->
`answer` (must cite chunk ids and row numbers) -> `check` (code, not the model: every number in the answer must be in
a retrieved chunk or SQL row at the precision written; one retry with the failing numbers, then
"not supported by the sources"). Tokens and estimated dollars are tracked per query in the graph state.

Backends, chosen by `AGENT_BACKEND`:
- `local`: BM25 over the landed chunks, read-only SQLite snapshot of the gold tables, and an extractive stand-in chat
  model (quotes the best matching source sentence; zero spend). Tests use LangChain's `FakeListChatModel`.
- `databricks`: `ChatDatabricks` on a Foundation Model API endpoint, `DatabricksVectorSearch` over the Delta Sync
  index, SQL through the Statement Execution API on a warehouse. Host and token come only from `DATABRICKS_HOST` and
  `DATABRICKS_TOKEN` (or the notebook / serving runtime).

Local run:

```bash
uv pip install -p .venv/bin/python -e ".[spark,agent,dev]"
.venv/bin/python scripts/build_agent_local.py    # chunks JSONL + Delta, silver/gold, SQLite snapshot (Spark, ~1 min)
.venv/bin/python scripts/eval_agent.py           # 20 questions, MLflow file store under data/mlruns
.venv/bin/python -m pytest -q tests/test_agent.py
```

Local eval (2026-11-28, 20 questions, 36 write-ups, 270 chunks, 0 documents excluded by the PII filter):
doc recall@5 1.00 (18 of 18 doc questions), number-support rate 1.00, expected-number hit 0.20, about 1,090 tokens
and $0.0006 per query at the placeholder price. The extractive stand-in cannot invent a number, so support 1.00 and
hit 0.20 measure plumbing and retrieval, not answer quality; those need the real endpoint.

Deploy once a workspace exists (after the medallion steps above):

```bash
uv pip install -p .venv/bin/python -e ".[databricks]"
databricks warehouses list                        # pick the warehouse id for the SQL tool
.venv/bin/python scripts/build_agent_local.py     # makes data/landing/research_chunks.jsonl (PII-filtered)
databricks fs cp data/landing/research_chunks.jsonl dbfs:/Volumes/lakehouse/hl/landing/ --overwrite
databricks bundle deploy -t dev -var warehouse_id=<id>
databricks bundle run research_agent -t dev       # Delta table, Vector Search endpoint + index, MLflow eval
```

Then set the job parameter `deploy` to `true` (or run the last notebook cell) to register
`lakehouse.hl.research_agent` in Unity Catalog and `agents.deploy` it. Check first: that Free Edition offers Vector
Search and the chosen Foundation Model endpoint, the real per-token prices (set `AGENT_PRICE_IN_PER_M` and
`AGENT_PRICE_OUT_PER_M`; the defaults are placeholders), and that the warehouse identity holds SELECT on the two gold
tables only.

CV line: Built a LangGraph research agent over my own quant research write-ups and Delta trade tables, with a
read-only SQL guard and a code-level check that refuses any number not found in the sources, logged and evaluated
with MLflow (local backend measured; Databricks Vector Search and Model Serving backend written, not yet deployed).

## Run locally

```bash
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -e ".[spark,dev]"
.venv/bin/python -m pytest -q                  # gate tests (pure) + transform tests (Spark)
.venv/bin/python scripts/land.py               # public candles + copied bot logs into data/landing
.venv/bin/python scripts/run_local.py          # bronze, silver, gold, MLflow runs (view: mlflow ui)
```

Local Spark is capped at 2 GB driver memory and 2 cores. The Mac must be quiet first (load under 4, free memory 30 percent or more).

## Honest limits

- `alpha_t` is the t-stat of mean net per-trade return, not a factor-adjusted alpha; there is no factor data here. `net_sharpe` is per trade, not annualised. Both are labelled in each MLflow run.
- DSR deflates by the number of sleeves compared. The real quant_v4 trial count is larger, so a PASS here would still need the repo's own gate.
- Sample is about 95 closed trades across 8 sleeves, so most sleeves fail `n >= 30` by design.

## What to practise next for the exam

Run the Databricks backend for real: Vector Search sync behaviour, Model Serving through `agents.deploy`, the review
app, and `mlflow.genai.evaluate` with LLM judges against the same 20 questions.
