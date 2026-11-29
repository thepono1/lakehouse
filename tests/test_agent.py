import os
import sqlite3
import time

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from lakehouse.agent import corpus, graph, tools
from lakehouse.agent.graph import REFUSAL, build_graph, unsupported_numbers

CHUNKS = [
    {"doc_path": "research/a/RESULT.md", "chunk_id": "research/a/RESULT.md#0",
     "text": "The lowvol sleeve was killed: DSR 0.4123 on 612 trades, net -0.74% per trade."},
    {"doc_path": "research/b/KILLED.md", "chunk_id": "research/b/KILLED.md#0",
     "text": "Gap reversal had a break-even cost of 31bp against 3bp paid."},
]


class SpySQL:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def __call__(self, sql):
        self.calls.append(sql)
        return self.rows


def make(responses, rows=()):
    llm = FakeListChatModel(responses=responses)
    sql = SpySQL(list(rows))
    return build_graph(llm, tools.BM25Retriever(chunks=CHUNKS, k=2), sql), sql


# --- graph wiring ---------------------------------------------------------------------------------------------
def test_docs_question_retrieves_answers_and_passes_check():
    g, sql = make(["Lowvol was killed with DSR 0.41 over 612 trades [research/a/RESULT.md#0]."])
    s = g.invoke({"question": "Why was the lowvol strategy killed?"})
    assert s["route"] == "docs" and sql.calls == []
    assert s["chunks"][0]["doc_path"] == "research/a/RESULT.md"
    assert s["supported"] and s["attempts"] == 1 and s["answer"].startswith("Lowvol")
    assert s["tokens_in"] > 0 and s["tokens_out"] > 0 and s["cost_usd"] > 0


def test_both_route_runs_sql_and_rows_support_numbers():
    rows = [{"sleeve": "fast", "n_trades": 15, "mean_net_return": -0.01347}]
    g, sql = make(["SELECT sleeve FROM gold_trade_outcomes", "fast made 15 trades, mean -1.35% [row 1]"], rows)
    s = g.invoke({"question": "How many trades did the fast sleeve make and what was the backtest verdict?"})
    assert s["route"] == "both" and sql.calls == ["SELECT sleeve FROM gold_trade_outcomes"]
    assert s["chunks"] and s["rows"] == rows and s["supported"]


def test_numbers_route_skips_retrieval():
    g, _ = make(["SELECT 1 FROM gold_trade_outcomes", "15 trades [row 1]"], [{"n": 15}])
    s = g.invoke({"question": "How many trades did each sleeve make?"})
    assert s["route"] == "numbers" and s["chunks"] == [] and s["supported"]


def test_unsupported_answer_retries_once_with_the_failing_numbers():
    seen = []

    class SpyLLM(FakeListChatModel):
        def invoke(self, msgs, *a, **k):
            seen.append(msgs[-1].content)
            return super().invoke(msgs, *a, **k)

    llm = SpyLLM(responses=["DSR was 0.97 [research/a/RESULT.md#0]", "DSR was 0.41 [research/a/RESULT.md#0]"])
    g = build_graph(llm, tools.BM25Retriever(chunks=CHUNKS, k=2), SpySQL([]))
    s = g.invoke({"question": "What DSR did lowvol get in the research?"})
    assert s["attempts"] == 2 and s["supported"] and s["answer"] == "DSR was 0.41 [research/a/RESULT.md#0]"
    assert "0.97" in seen[1] and "Remove or correct" in seen[1]


def test_still_unsupported_after_retry_is_refused():
    g, _ = make(["DSR was 0.97 [x]", "DSR was 0.99 [x]", "DSR was 0.41 [x]"])
    s = g.invoke({"question": "What DSR did lowvol get in the research?"})
    assert s["attempts"] == 2 and not s["supported"]  # the third (correct) response is never requested
    assert s["answer"].startswith(REFUSAL) and "0.99" in s["answer"]


def test_rejected_sql_is_recorded_not_raised():
    def run(sql):
        return tools.guard_sql(sql) and []
    g = build_graph(FakeListChatModel(responses=["DROP TABLE gold_trade_outcomes", "I cannot answer from the sources."]),
                    tools.BM25Retriever(chunks=CHUNKS, k=2), run)
    s = g.invoke({"question": "How many trades did each sleeve make?"})
    assert s["sql_error"].startswith("rejected") and s["rows"] == [] and s["supported"]


# --- deterministic check ----------------------------------------------------------------------------------
@pytest.mark.parametrize("answer, bad", [
    ("DSR 0.41 on 612 trades, -0.74% each", []),       # rounded from 0.4123, sign ignored
    ("DSR 0.4123", []),
    ("DSR 0.42", ["0.42"]),                             # wrong rounding
    ("break-even 31bp vs 3bp [research/b/KILLED.md#0]", []),
    ("613 trades", ["613"]),
    ("1,000 trades", ["1000"]),
    ("from 2026-10-01", ["2026-10-01"]),
    ("sleeve v2 [chunk 99]", []),                       # identifiers and citations are not claims
])
def test_unsupported_numbers(answer, bad):
    assert unsupported_numbers(answer, CHUNKS, []) == bad


def test_row_fractions_support_percent_and_question_numbers_count():
    rows = [{"mean_net_return": -0.0154, "win": True}]
    assert unsupported_numbers("-1.54% mean", [], rows) == []
    assert unsupported_numbers("1.6%", [], rows) == ["1.6"]
    assert unsupported_numbers("in the last 30 days", [], [], question="last 30 days?") == []


def test_route_question():
    assert graph.route_question("Why was gap reversal killed?") == "docs"
    assert graph.route_question("What is the total net pnl of the fast sleeve?") == "numbers"
    assert graph.route_question("What average return per trade did micro-pullback make?") == "both"
    assert graph.route_question("How many trades did the sleeve make, and what was the verdict?") == "both"
    assert graph.route_question("Tell me about pre-FOMC") == "docs"


# --- SQL guard --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sql", [
    "SELECT * FROM gold_trade_outcomes",
    "select sleeve, avg(net_return) from gold_trade_outcomes group by sleeve;",
    "WITH t AS (SELECT * FROM gold_trade_outcomes) SELECT * FROM t JOIN gold_candle_features f ON t.coin = f.coin",
    "SELECT * FROM (SELECT coin FROM gold_candle_features) x",
])
def test_guard_accepts_reads_of_whitelisted_tables(sql):
    assert tools.guard_sql(sql)


@pytest.mark.parametrize("sql, why", [
    ("DELETE FROM gold_trade_outcomes", "only SELECT"),
    ("INSERT INTO gold_trade_outcomes VALUES (1)", "only SELECT"),
    ("SELECT * FROM gold_trade_outcomes; DROP TABLE gold_trade_outcomes", "more than one"),
    ("SELECT * FROM bronze_trades", "not allowed"),
    ("SELECT * FROM lakehouse.hl.gold_trade_outcomes", "not allowed"),
    ("SELECT * FROM gold_trade_outcomes, silver_trades", "not allowed"),
    ("SELECT * FROM gold_trade_outcomes JOIN sqlite_master ON 1=1", "not allowed"),
    ("SELECT * FROM (SELECT * FROM secrets) x", "not allowed"),
    ("SELECT * FROM read_files('/Volumes/x')", "forbidden function"),
    ("WITH x AS (DELETE FROM gold_trade_outcomes) SELECT 1 FROM x", "forbidden"),
    ("SELECT * INTO copy FROM gold_trade_outcomes", "forbidden"),
    ("SELECT * FROM gold_trade_outcomes -- ; DROP", "comments"),
    ("SELECT * FROM gold_trade_outcomes WHERE exists(SELECT * FROM`bronze_trades`)", "not allowed"),
    ("SELECT * FROM gold_trade_outcomes JOIN`silver_trades` ON 1=1", "not allowed"),
    ("SELECT * FROM gold_trade_outcomes TABLESAMPLE (10 PERCENT), silver_trades", "cannot parse"),
    ("SELECT secret('scope', 'key') FROM gold_trade_outcomes", "forbidden function"),
    ("SELECT ai_query('endpoint', sleeve) FROM gold_trade_outcomes", "forbidden function"),
    ("SELECT 1", "no table"),
    ("", "empty"),
])
def test_guard_rejects(sql, why):
    with pytest.raises(tools.SQLRejected, match=why):
        tools.guard_sql(sql)


def test_sqlite_runner_reads_and_caps_rows(tmp_path):
    db = tmp_path / "g.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE gold_trade_outcomes (sleeve, net_return)")
    con.executemany("INSERT INTO gold_trade_outcomes VALUES (?, ?)", [("s", i) for i in range(80)])
    con.commit()
    con.close()
    run = tools.sqlite_runner(str(db))
    assert len(run("SELECT * FROM gold_trade_outcomes")) == tools.MAX_ROWS
    with pytest.raises(tools.SQLRejected):
        run("UPDATE gold_trade_outcomes SET net_return = 0")


# --- corpus + PII filter ----------------------------------------------------------------------------------
@pytest.mark.parametrize("text, reason", [
    ("mail me at someone@example.com", "email"),
    ("call +44 7700 900123 now", "phone"),
    ("key 0x" + "ab" * 32, "private_key"),
    ("OPENAI sk-" + "a" * 30, "api_key"),
    ("api_key = abcdefghijklmnop1234", "api_key"),
    ("Sharpe 0.55 over 9 years, +0.12% per trade, wallet 0x" + "ab" * 20, None),  # an address is public
])
def test_pii_reason(text, reason):
    assert corpus.pii_reason(text) == reason


def test_find_docs_dedupes_newest_and_build_counts_exclusions(tmp_path):
    a, b = tmp_path / "a" / "x", tmp_path / "b" / "x"
    a.mkdir(parents=True), b.mkdir(parents=True)
    (a / "RESULT.md").write_text("old")
    (b / "RESULT.md").write_text("# Result\n\nnew text\n\n## Detail\n\nmore")
    os.utime(a / "RESULT.md", (time.time() - 100,) * 2)
    (b / "leak_KILLED.md").write_text("contact me@x.io")
    (b / "notes.md").write_text("not a write-up")
    docs = corpus.find_docs([str(tmp_path / "a"), str(tmp_path / "b")])
    assert set(docs) == {"research/x/RESULT.md", "research/x/leak_KILLED.md"}
    assert docs["research/x/RESULT.md"].read_text().startswith("# Result")
    rows, excluded = corpus.build_chunks(docs)
    assert excluded == {"email": 1}
    assert [r["chunk_id"] for r in rows] == ["research/x/RESULT.md#0", "research/x/RESULT.md#1"]


def test_chunk_size_bound():
    parts = corpus.chunk("\n\n".join(["word " * 100] * 10) + "\n\n" + "x" * 3000, size=600)
    assert max(map(len, parts)) <= 600 and "".join(parts).count("x") == 3000
