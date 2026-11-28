"""Evaluate the research agent on eval/agent_questions.jsonl and log everything to MLflow.

Logs the graph with models-from-code, traces every question (mlflow.langchain.autolog), and records
doc recall@5, number-support rate, expected-number hit rate and cost per query.
Local: AGENT_BACKEND=local (default), file store under data/mlruns, zero spend."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mlflow  # noqa: E402

from lakehouse import config, io  # noqa: E402
from lakehouse.agent import graph  # noqa: E402
from lakehouse.agent.backends import get_backend  # noqa: E402


PIP_REQUIREMENTS = ["mlflow-skinny>=3.1,<4", "langgraph>=1.0", "langchain>=1.0", "langchain-core>=1.0", "rank_bm25",
                    "databricks-langchain", "databricks-vectorsearch", "databricks-sdk"]


def number_hit(expected: str, answer: str) -> bool:
    d = len(expected.split(".")[1]) if "." in expected else 0
    return any(
        abs(round(float(n), d) - float(expected)) < 10 ** -(d + 6) for n in graph.numbers_in(answer) if not n.count("-")
    )


def main(questions_path: str = str(ROOT / "eval/agent_questions.jsonl")) -> dict:
    if not io.on_databricks():
        mlflow.set_tracking_uri(config.AGENT_MLFLOW_URI)
    else:  # serverless hides spark.mlflow.* confs
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment("lakehouse-agent-eval" if not io.on_databricks() else "/Shared/lakehouse-agent-eval")
    mlflow.langchain.autolog()
    b = get_backend()
    agent = graph.build_graph(b.llm, b.retriever, b.run_sql)
    questions = [json.loads(line) for line in open(questions_path)]

    with mlflow.start_run(run_name=f"agent-eval-{b.name}"):
        mlflow.log_params(
            {
                "backend": b.name,
                "n_questions": len(questions),
                "llm": type(b.llm).__name__,
                "max_answer_attempts": graph.MAX_ANSWER_ATTEMPTS,
                "price_in_per_m": config.PRICE_IN_PER_M,
                "price_out_per_m": config.PRICE_OUT_PER_M,
            }
        )
        info = mlflow.langchain.log_model(
            lc_model=str(ROOT / "src/lakehouse/agent/model.py"),
            name="research_agent",
            input_example={"question": questions[0]["question"]},
            code_paths=[str(ROOT / "src/lakehouse")],  # serving imports lakehouse.agent from here
            pip_requirements=PIP_REQUIREMENTS,
            resources=b.resources,  # Agent Framework passes auth for exactly these to the served model
        )
        rows = []
        for q in questions:
            s = agent.invoke({"question": q["question"]})
            paths = list(dict.fromkeys(c["doc_path"] for c in s.get("chunks", [])))
            rows.append(
                {
                    "question": q["question"],
                    "route": s["route"],
                    "expected_doc": q["expected_doc"],
                    "doc_hit_at_5": q["expected_doc"] in paths[:5] if q["expected_doc"] else None,
                    "supported": s["supported"],
                    "attempts": s["attempts"],
                    "expected_number_hit": sum(number_hit(n, s["answer"]) for n in q["expected_numbers"])
                    / max(len(q["expected_numbers"]), 1),
                    "tokens": s["tokens_in"] + s["tokens_out"],
                    "cost_usd": s["cost_usd"],
                    "sql_error": s.get("sql_error", ""),
                    "answer": s["answer"],
                }
            )
        doc_rows = [r for r in rows if r["doc_hit_at_5"] is not None]
        metrics = {
            "doc_recall_at_5": sum(r["doc_hit_at_5"] for r in doc_rows) / len(doc_rows),
            "number_support_rate": sum(r["supported"] for r in rows) / len(rows),
            "expected_number_hit_rate": sum(r["expected_number_hit"] for r in rows) / len(rows),
            "retry_rate": sum(r["attempts"] > 1 for r in rows) / len(rows),
            "tokens_per_query": sum(r["tokens"] for r in rows) / len(rows),
            "cost_per_query_usd": sum(r["cost_usd"] for r in rows) / len(rows),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"rows": rows}, "eval_rows.json")
    return {"metrics": metrics, "rows": rows, "model_uri": info.model_uri}


if __name__ == "__main__":
    out = main()
    for r in out["rows"]:
        print(
            f"{'HIT ' if r['doc_hit_at_5'] else 'MISS' if r['doc_hit_at_5'] is False else 'SQL '} "
            f"{r['route']:7} sup={r['supported']!s:5} nums={r['expected_number_hit']:.2f} {r['question'][:70]}"
        )
    print(json.dumps({k: round(v, 6) for k, v in out["metrics"].items()}, indent=1))
    t = mlflow.search_traces(max_results=1, return_type="list")
    if t:
        print("last trace", t[0].info.trace_id, [(sp.name, round((sp.end_time_ns - sp.start_time_ns) / 1e6, 1))
                                                   for sp in t[0].data.spans])
