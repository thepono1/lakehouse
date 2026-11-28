"""MLflow models-from-code entry point: mlflow.langchain.log_model(lc_model=<this file>) logs the graph as code,
so no pickling. The backend comes from AGENT_BACKEND (local | databricks) at load time."""
import mlflow

from lakehouse.agent.backends import get_backend
from lakehouse.agent.graph import build_graph

b = get_backend()
mlflow.models.set_model(build_graph(b.llm, b.retriever, b.run_sql))
