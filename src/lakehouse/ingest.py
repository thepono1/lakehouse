"""Landing-zone ingestion (runs on a laptop, no Spark). Writes JSONL files that the bronze notebook reads.

Why separate: Databricks Free Edition limits outbound internet from compute, so the reliable path is
land files first (local script or `databricks fs cp` into a Volume), then process in the workspace."""
import json
import sqlite3
import time
from pathlib import Path

import requests

from . import config

MS = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def fetch_candles(coin: str, interval: str, start_ms: int, end_ms: int, session=requests) -> list[dict]:
    """candleSnapshot returns at most 5000 bars; page forward until the window is covered."""
    out, cursor = [], start_ms
    while cursor < end_ms:
        body = {"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": cursor, "endTime": end_ms}}
        r = session.post(config.HL_INFO_URL, json=body, timeout=30)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        out.extend(rows)
        nxt = int(rows[-1]["t"]) + MS[interval]
        if nxt <= cursor:
            break
        cursor = nxt
        time.sleep(0.3)  # polite: public endpoint
    return out


def land_candles(coins: list[str], interval: str, start_ms: int, end_ms: int, landing: Path) -> int:
    landing.mkdir(parents=True, exist_ok=True)
    ingest_ms = int(time.time() * 1000)
    n = 0
    with open(landing / f"candles_{interval}.jsonl", "w") as f:
        for coin in coins:
            for row in fetch_candles(coin, interval, start_ms, end_ms):
                # keep HL's raw string fields; add only lineage metadata
                row = {("t_close" if k == "T" else k): v for k, v in row.items()}  # Spark JSON is case-insensitive: t and T collide
                f.write(json.dumps({**row, "interval": interval, "_ingest_ms": ingest_ms}) + "\n")
                n += 1
    return n


def land_trades(db_path: Path, landing: Path) -> int:
    """Read-only export of the positions table (copied from the trading host) to JSONL."""
    landing.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("select * from positions").fetchall()
    with open(landing / "trades.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(dict(r)) + "\n")
    return len(rows)


def traded_coins(db_path: Path) -> list[str]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    return [r[0] for r in con.execute("select distinct coin from positions order by coin")]
