"""LangGraph research analyst: route -> retrieve -> query_numbers -> answer -> check (-> answer once more).

The model writes SQL and the answer. Routing and the final number check are plain code: the check is the
guardrail, so it must not be something the model can talk its way past."""

import json
import re
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .. import config
from . import tools

REFUSAL = "not supported by the sources"
MAX_ANSWER_ATTEMPTS = 2  # first answer plus one retry with the failing numbers

SCHEMA = {
    config.GOLD_OUTCOMES: "trade_id, sleeve, coin, side, entry_at, exit_at, entry_px, exit_px, notional_usd, pnl_usd, "
    "fees_usd, net_pnl_usd, net_return, win, close_reason, bar_atr_pct, bar_vol_z",
    config.GOLD_FEATURES: "coin, interval, open_ts, open, high, low, close, volume, ret, atr, atr_pct, vol_z",
}
SQL_PROMPT = (
    "TASK: SQL. Write ONE read-only SELECT that answers the question. Tables and columns:\n"
    + "\n".join(f"{t}({c})" for t, c in SCHEMA.items())
    + "\nNo other tables. Return only the SQL, no prose, no comments."
)
ANSWER_PROMPT = (
    "TASK: ANSWER. Answer the question using ONLY the sources and rows below. Cite every claim: "
    "[<chunk_id>] for a source, [row N] for a SQL row. Every number you write must appear in a source or "
    "row. If the sources do not answer it, say you cannot answer from the sources."
)

# SQL-only needs an entity that lives in the gold tables; a numeric question about a write-up goes to both.
TABLE_WORDS = re.compile(r"\b(sleeves?|coins?|bots?|live|fees?|notional|candles?|bars?|atr|volume)\b", re.I)
NUMBER_WORDS = re.compile(r"\b(how many|count|total|sum|average|mean|median|pnl|p&l|net return|win rate|"
                          r"largest|smallest|best|worst)\b", re.I)
DOC_WORDS = re.compile(r"\b(why|verdict|killed|kill|result|research|backtest|dsr|sharpe|hypothesis|strategy|"
                       r"conclusion|finding|audit|spec|tested|test)\b", re.I)


class AgentState(TypedDict, total=False):
    question: str
    route: str  # docs | numbers | both
    chunks: list[dict]
    sql: str
    sql_error: str
    rows: list[dict]
    answer: str
    attempts: int
    unsupported: list[str]
    supported: bool
    tokens_in: int
    tokens_out: int
    cost_usd: float


def route_question(q: str) -> str:
    if TABLE_WORDS.search(q):
        return "both" if DOC_WORDS.search(q) else "numbers"
    return "both" if NUMBER_WORDS.search(q) and not DOC_WORDS.search(q) else "docs"


# --- the deterministic number check -------------------------------------------------------------------------
_DATE = r"\d{4}-\d{2}-\d{2}"
_NUM = rf"{_DATE}|(?<![A-Za-z_\d.])\d[\d,]*(?:\.\d+)?"


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text)  # citations hold chunk ids and row numbers, not claims
    return [n.replace(",", "") for n in re.findall(_NUM, text)]


def _source_values(chunks: list[dict], rows: list[dict], question: str) -> tuple[set[str], list[float]]:
    tokens = set()
    for t in [question, *(c["text"] for c in chunks)]:
        tokens.update(numbers_in(t))
    vals = []
    for r in rows:
        for v in r.values():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                vals += [abs(float(v)), abs(float(v)) * 100]  # a fraction may be written as a percent
            elif isinstance(v, str):
                tokens.update(numbers_in(v))
    vals += [float(t) for t in tokens if re.fullmatch(r"\d+(?:\.\d+)?", t)]
    return tokens, vals


def unsupported_numbers(answer: str, chunks: list[dict], rows: list[dict], question: str = "") -> list[str]:
    """A number is supported if a source holds it at the precision the answer wrote it (0.1234 supports 0.12)."""
    tokens, vals = _source_values(chunks, rows, question)
    bad = []
    for n in numbers_in(answer):
        if n in tokens:
            continue
        if re.fullmatch(_DATE, n):
            bad.append(n)
            continue
        x = float(n)
        d = len(n.split(".")[1]) if "." in n else 0
        if not any(abs(round(v, d) - x) < 10 ** -(d + 6) for v in vals):
            bad.append(n)
    return list(dict.fromkeys(bad))


# --- graph ------------------------------------------------------------------------------------------------
def _usage(msg, prompt_chars: int) -> tuple[int, int]:
    u = getattr(msg, "usage_metadata", None) or {}
    # shortcut: chars/4 when the model reports no usage (the fake models), real endpoints report it
    return u.get("input_tokens") or prompt_chars // 4, u.get("output_tokens") or len(msg.content) // 4


def _call(llm, state: AgentState, system: str, human: str) -> tuple[str, dict]:
    msg = llm.invoke([SystemMessage(system), HumanMessage(human)])
    tin, tout = _usage(msg, len(system) + len(human))
    tin, tout = state.get("tokens_in", 0) + tin, state.get("tokens_out", 0) + tout
    cost = (tin * config.PRICE_IN_PER_M + tout * config.PRICE_OUT_PER_M) / 1e6
    return msg.content.strip(), {"tokens_in": tin, "tokens_out": tout, "cost_usd": round(cost, 6)}


def build_graph(llm, retriever, run_sql):
    def route(state: AgentState):
        return {
            "route": route_question(state["question"]),
            "attempts": 0,
            "chunks": [],
            "rows": [],
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
        }

    def retrieve(state: AgentState):
        docs = retriever.invoke(state["question"])
        return {
            "chunks": [
                {"chunk_id": d.metadata["chunk_id"], "doc_path": d.metadata["doc_path"], "text": d.page_content}
                for d in docs
            ]
        }

    def query_numbers(state: AgentState):
        sql, usage = _call(llm, state, SQL_PROMPT, state["question"])
        sql = re.sub(r"^```\w*|```$", "", sql.strip()).strip()
        try:
            return {"sql": sql, "rows": run_sql(sql), "sql_error": "", **usage}
        except tools.SQLRejected as e:
            return {"sql": sql, "rows": [], "sql_error": f"rejected: {e}", **usage}

    def answer(state: AgentState):
        ctx = "\n\n".join(f"[{c['chunk_id']}]\n{c['text']}" for c in state.get("chunks", []))
        rows = "\n".join(f"[row {i}] {json.dumps(r, default=str)}" for i, r in enumerate(state.get("rows", []), 1))
        human = f"QUESTION: {state['question']}\n\nSOURCES:\n{ctx or '(none)'}\n\nROWS:\n{rows or '(none)'}"
        if state.get("unsupported"):
            human += (
                "\n\nYOUR LAST ANSWER used numbers that are in no source or row: "
                f"{', '.join(state['unsupported'])}. Remove or correct them."
            )
        text, usage = _call(llm, state, ANSWER_PROMPT, human)
        return {"answer": text, "attempts": state.get("attempts", 0) + 1, **usage}

    def check(state: AgentState):
        bad = unsupported_numbers(state["answer"], state.get("chunks", []), state.get("rows", []), state["question"])
        if not bad:
            return {"unsupported": [], "supported": True}
        out = {"unsupported": bad, "supported": False}
        if state["attempts"] >= MAX_ANSWER_ATTEMPTS:
            out["answer"] = f"{REFUSAL} (unsupported numbers: {', '.join(bad)})"
        return out

    g = StateGraph(AgentState)
    for name, fn in [
        ("route", route),
        ("retrieve", retrieve),
        ("query_numbers", query_numbers),
        ("answer", answer),
        ("check", check),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route", lambda s: "query_numbers" if s["route"] == "numbers" else "retrieve", ["retrieve", "query_numbers"]
    )
    g.add_conditional_edges(
        "retrieve", lambda s: "query_numbers" if s["route"] == "both" else "answer", ["query_numbers", "answer"]
    )
    g.add_edge("query_numbers", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges(
        "check",
        lambda s: "answer" if not s["supported"] and s["attempts"] < MAX_ANSWER_ATTEMPTS else END,
        ["answer", END],
    )
    return g.compile()
