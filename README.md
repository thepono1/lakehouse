# lakehouse

A Databricks lakehouse plus a LangGraph research agent, built on Databricks Free Edition.

- **Pipeline:** trade logs, price candles and research write-ups land in a Unity Catalog Volume. A serverless job cleans them into bronze, silver and gold Delta tables, and MLflow logs a pass or fail for each trading sleeve against fixed statistical gates.
- **Agent:** a LangGraph `StateGraph` (route, retrieve, query numbers, answer, number check). Retrieval uses Databricks Vector Search plus BM25, numbers come from read-only SQL on the gold tables, and the model is Llama 3.3 70B via `ChatDatabricks` (`databricks-langchain`). A deterministic check compares every number in the draft answer with its sources and allows one retry.
- **Evaluation:** 20 fixed questions, logged to MLflow with `mlflow.langchain.autolog`.

| Measure (live Databricks backend) | Result |
|---|---|
| Right write-up in the top 5 results | 20 / 20 |
| Numbers in answers that the code check confirmed | 95% |
| Answers containing the expected number | 70% |
| Answers that needed the retry | 1 / 20 |
| Tokens per question | about 1,400 |

## Layout

- `src/lakehouse/`: transforms (pure PySpark), pipeline stages, gates, and `agent/` (graph, tools, backends, Vector Search).
- `notebooks/`: one notebook per job task.
- `resources/`, `databricks.yml`: the Asset Bundle (schema, Volume, two jobs).
- `tests/`: 29 unit tests. The agent graph also runs locally with stub backends.
- `LEARNING.md`: how each part maps to the Databricks Generative AI Engineer Associate topics.

## Data

No data is included. The corpus, trade logs and the 20-question eval set are private. `eval/example_questions.jsonl` shows the format; to run the eval, copy it to `eval/agent_questions.jsonl` with your own questions.

## Run

```
uv sync && uv run pytest
databricks bundle deploy && scripts/push_code.sh
databricks bundle run hl_medallion && databricks bundle run research_agent
```
