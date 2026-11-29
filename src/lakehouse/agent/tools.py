"""Agent tools: a read-only SQL guard plus SQL runners, and the local BM25 retriever.

The guard is the trust boundary (the SQL text comes from a model). It fails closed: anything it cannot
prove is a single SELECT over whitelisted tables is rejected. Defence in depth: the local runner opens SQLite
read-only, and on Databricks the warehouse identity should hold SELECT on the gold tables only."""

import re
import sqlite3

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .. import config

MAX_ROWS = 50
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|replace|grant|revoke|copy|attach|detach|pragma"
    r"|vacuum|optimize|call|exec|execute|set|use|load|install|refresh|restore|msck|analyze|into)\b",
    re.I,
)
# Functions that reach outside the whitelisted tables, read secrets or spend money (Databricks SQL and SQLite).
FORBIDDEN_FUNCS = re.compile(
    r"\b(secret|try_secret|list_secrets|ai_\w+|vector_search|http_request|read_files|read_kafka|read_kinesis"
    r"|read_pubsub|read_pulsar|read_statestore|cloud_files_state|java_method|reflect|try_reflect|identifier"
    r"|load_extension|readfile|writefile)\s*\(",
    re.I,
)
CLAUSE_END = re.compile(r"\b(where|group|order|limit|having|join|on|union|intersect|except|window|qualify)\b|\)", re.I)


class SQLRejected(ValueError):
    pass


def _from_tables(sql: str) -> list[str]:
    """Every table named after FROM (including comma lists) or JOIN. Subqueries start with '(' and are skipped."""
    names = re.findall(r"\bjoin\b\s*([`\"\w.]+)", sql, re.I)
    for m in re.finditer(r"\bfrom\b\s*", sql, re.I):  # no whitespace needed: FROM`t` is valid SQL
        rest = sql[m.end() :]
        end = CLAUSE_END.search(rest)
        for part in (rest[: end.start()] if end else rest).split(","):
            part = part.strip()
            if part and not part.startswith("("):
                if "(" in part:  # e.g. TABLESAMPLE (...): the ')' cut the list short, so later tables would be missed
                    raise SQLRejected(f"cannot parse table list: {part}")
                names.append(part.split()[0])
    return [n.strip('`"').lower() for n in names]


def guard_sql(sql: str, allowed: tuple[str, ...] = config.SQL_TABLES) -> str:
    s = sql.strip().rstrip(";").strip()
    if not s:
        raise SQLRejected("empty statement")
    if "--" in s or "/*" in s:
        raise SQLRejected("comments are not allowed")
    if ";" in s:
        raise SQLRejected("more than one statement")
    if not re.match(r"(select|with)\b", s, re.I):
        raise SQLRejected("only SELECT is allowed")
    if m := FORBIDDEN.search(s):
        raise SQLRejected(f"forbidden keyword: {m.group(1)}")
    if m := FORBIDDEN_FUNCS.search(s):
        raise SQLRejected(f"forbidden function: {m.group(1)}")
    ctes = {c.lower() for c in re.findall(r"(?:\bwith|,)\s*(\w+)\s+as\s*\(", s, re.I)}
    tables = _from_tables(s)
    if not tables:
        raise SQLRejected("no table referenced")
    bad = [t for t in tables if t not in ctes and t not in allowed]
    if bad:
        raise SQLRejected(f"table not allowed: {', '.join(bad)} (allowed: {', '.join(allowed)})")
    return s


def sqlite_runner(path: str = config.AGENT_LOCAL_SQLITE):
    def run(sql: str) -> list[dict]:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            cur = con.execute(guard_sql(sql))
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchmany(MAX_ROWS)]
        finally:
            con.close()

    return run


def databricks_runner(warehouse_id: str = config.SQL_WAREHOUSE_ID):
    """Statement Execution API on a SQL warehouse. WorkspaceClient() authenticates from DATABRICKS_HOST and
    DATABRICKS_TOKEN in the environment, or from the notebook / serving runtime; nothing is read from files."""
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()

    def run(sql: str) -> list[dict]:
        r = w.statement_execution.execute_statement(
            statement=guard_sql(sql),
            warehouse_id=warehouse_id,
            catalog=config.CATALOG,
            schema=config.SCHEMA,
            wait_timeout="30s",
            row_limit=MAX_ROWS,
        )
        if r.status.state.value != "SUCCEEDED":
            raise RuntimeError(f"statement {r.status.state.value}: {r.status.error}")
        cols = [c.name for c in r.manifest.schema.columns]
        return [dict(zip(cols, row)) for row in (r.result.data_array or [])]

    return run


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever(BaseRetriever):
    """In-process lexical retriever over the landed chunks (the local stand-in for Vector Search)."""

    chunks: list[dict]
    k: int = 5
    index: object = None

    def model_post_init(self, _):
        from rank_bm25 import BM25Okapi

        self.index = BM25Okapi([_tokens(c["doc_path"] + " " + c["text"]) for c in self.chunks])

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        scores = self.index.get_scores(_tokens(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[: self.k]
        return [
            Document(
                page_content=self.chunks[i]["text"],
                metadata={"doc_path": self.chunks[i]["doc_path"], "chunk_id": self.chunks[i]["chunk_id"]},
            )
            for i in top
        ]
