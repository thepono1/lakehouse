"""Research corpus: Jordan's quant_v4 write-ups (KILLED / VERDICT / RESULT / AUDIT markdown), PII-filtered and
chunked. Pure Python: land_chunks writes JSONL to the landing zone, write_chunks turns it into the Delta table."""

import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

from .. import config

PATTERNS = ("*KILLED*.md", "*VERDICT*.md", "*RESULT*.md", "*AUDIT*.md")
MAX_FILES = 200
CHUNK_CHARS = 1200

# A document that matches any of these is dropped whole (not redacted): a leak in one place often means more.
PII = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<![\w.])(?:\+\d{1,3}[ -]?\d{2,5}[ -]?\d{3,4}[ -]?\d{3,4}|07\d{3} ?\d{6})(?![\w.])"),
    "private_key": re.compile(r"\b0x[0-9a-fA-F]{64}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "api_key": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|dapi[0-9a-f]{32}|gh[pousr]_[A-Za-z0-9]{30,}|xox[abprs]-[\w-]{10,}"
        r"|fc-[0-9a-f]{20,})\b|(?i:\b(?:api[_-]?key|secret|token|password)\b\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+]{12,})"
    ),
}


def pii_reason(text: str) -> str | None:
    return next((name for name, rx in PII.items() if rx.search(text)), None)


def find_docs(roots: list[str] = config.RESEARCH_ROOTS, cap: int = MAX_FILES) -> dict[str, Path]:
    """research/<relative path> -> file. Roots overlap (worktrees of one repo), so the newest copy of each path wins."""
    best: dict[str, Path] = {}
    for root in (r for pat in roots for r in sorted(glob.glob(pat))):
        for pat in PATTERNS:
            for f in Path(root).rglob(pat):
                key = "research/" + f.relative_to(root).as_posix()
                if key not in best or f.stat().st_mtime > best[key].stat().st_mtime:
                    best[key] = f
    return dict(sorted(best.items())[:cap])


def chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-packed chunks of at most ~size chars. A heading starts a new chunk so sections stay whole."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if cur and (len(cur) + len(para) > size or para.startswith("#")):
            out.append(cur)
            cur = ""
        while len(para) > size:  # one huge table or paragraph
            out.append(para[:size])
            para = para[size:]
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def build_chunks(docs: dict[str, Path]) -> tuple[list[dict], Counter]:
    rows, excluded = [], Counter()
    for doc_path, f in docs.items():
        text = f.read_text(errors="replace")
        reason = pii_reason(text)
        if reason:
            excluded[reason] += 1
            continue
        rows += [{"doc_path": doc_path, "chunk_id": f"{doc_path}#{i}", "text": t} for i, t in enumerate(chunk(text))]
    return rows, excluded


def land_chunks(landing: str = config.LANDING) -> dict:
    docs = find_docs()
    rows, excluded = build_chunks(docs)
    os.makedirs(landing, exist_ok=True)
    with open(os.path.join(landing, config.RESEARCH_CHUNKS_FILE), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return {"docs_found": len(docs), "docs_excluded": dict(excluded), "chunks": len(rows)}


def read_landed(landing: str = config.LANDING) -> list[dict]:
    with open(os.path.join(landing, config.RESEARCH_CHUNKS_FILE)) as fh:
        return [json.loads(line) for line in fh]


def write_chunks(spark, landing: str = config.LANDING) -> int:
    """Landed JSONL -> Delta gold_research_chunks. On Databricks, Change Data Feed is switched on because a
    Delta Sync vector index requires it."""
    from .. import io

    df = spark.read.json(os.path.join(landing, config.RESEARCH_CHUNKS_FILE)).select("chunk_id", "doc_path", "text")
    io.write_table(df, config.GOLD_CHUNKS)
    if io.on_databricks():
        spark.sql(f"ALTER TABLE {io.fqn(config.GOLD_CHUNKS)} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    return df.count()
