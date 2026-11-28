"""One factory, two backends. local: BM25 over the landed chunks, read-only SQLite snapshot of the gold tables,
and a zero-cost extractive stand-in model. databricks: ChatDatabricks + DatabricksVectorSearch + a SQL warehouse."""

import re
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .. import config
from . import corpus, tools

LOCAL_SQL = (
    "SELECT sleeve, COUNT(*) AS n_trades, SUM(win) AS wins, ROUND(SUM(net_pnl_usd), 2) AS net_pnl_usd, "
    "ROUND(AVG(net_return), 4) AS mean_net_return FROM gold_trade_outcomes GROUP BY sleeve ORDER BY sleeve"
)


@dataclass
class Backend:
    name: str
    llm: object
    retriever: object
    run_sql: object
    resources: list | None = None  # mlflow.models.resources the served model needs credentials for


class ExtractiveChatModel(BaseChatModel):
    """Local stand-in for a chat endpoint, no network and no money. For SQL it returns one fixed per-sleeve summary;
    for an answer it quotes the source sentence that best overlaps the question, with its citation.
    It measures the plumbing and the retriever, not a model's faithfulness (it cannot invent a number)."""

    @property
    def _llm_type(self) -> str:
        return "extractive-local"

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        system, human = messages[0].content, messages[-1].content
        text = LOCAL_SQL if system.startswith("TASK: SQL") else self._extract(human)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    @staticmethod
    def _extract(human: str) -> str:
        q = human.split("\n", 1)[0].removeprefix("QUESTION: ")
        qwords = set(re.findall(r"[a-z0-9]{3,}", q.lower()))
        best, best_score, cite = "", 0, ""
        for block in re.split(r"\n(?=\[)", human.split("SOURCES:\n", 1)[-1].split("\n\nROWS:")[0]):
            m = re.match(r"\[([^\]]+)\]\n?(.*)", block, re.S)
            if not m:
                continue
            for sent in re.split(r"(?<=[.!?])\s+|\n", m.group(2)):
                score = len(qwords & set(re.findall(r"[a-z0-9]{3,}", sent.lower())))
                if score > best_score:
                    best, best_score, cite = sent.strip(), score, m.group(1)
        parts = [f"{best} [{cite}]"] if best else []
        rows = human.split("\n\nROWS:\n", 1)[-1].split("\n\nYOUR LAST")[0]
        parts += [
            line for line in rows.splitlines() if line.startswith("[row") and any(w in line.lower() for w in qwords)
        ]
        return "\n".join(parts) or "I cannot answer from the sources."


def local_backend(llm=None) -> Backend:
    return Backend(
        "local", llm or ExtractiveChatModel(), tools.BM25Retriever(chunks=corpus.read_landed()), tools.sqlite_runner()
    )


def databricks_backend() -> Backend:
    from databricks_langchain import ChatDatabricks, DatabricksVectorSearch

    from mlflow.models.resources import (
        DatabricksServingEndpoint,
        DatabricksSQLWarehouse,
        DatabricksTable,
        DatabricksVectorSearchIndex,
    )

    from .. import io

    vs = DatabricksVectorSearch(
        endpoint=config.VS_ENDPOINT, index_name=config.VS_INDEX, columns=["chunk_id", "doc_path", "text"]
    )
    return Backend(
        "databricks",
        ChatDatabricks(endpoint=config.LLM_ENDPOINT, temperature=0),
        vs.as_retriever(search_kwargs={"k": 5}),
        tools.databricks_runner(),
        [
            DatabricksServingEndpoint(endpoint_name=config.LLM_ENDPOINT),
            DatabricksServingEndpoint(endpoint_name=config.EMBEDDING_ENDPOINT),
            DatabricksVectorSearchIndex(index_name=config.VS_INDEX),
            DatabricksSQLWarehouse(warehouse_id=config.SQL_WAREHOUSE_ID),
            *(DatabricksTable(table_name=io.fqn(t)) for t in config.SQL_TABLES),
        ],
    )


def get_backend(name: str = config.AGENT_BACKEND) -> Backend:
    if name == "local":
        return local_backend()
    if name == "databricks":
        return databricks_backend()
    raise ValueError(f"unknown AGENT_BACKEND {name!r} (local | databricks)")
