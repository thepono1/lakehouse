"""Fetch public HL candles + export the copied bot logs into data/landing. Run: python scripts/land.py"""
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lakehouse import ingest  # noqa: E402

root = Path(__file__).resolve().parents[1]
landing, raw = root / "data/landing", root / "data/raw"
now = int(time.time() * 1000)
coins = ingest.traded_coins(raw / "hl_trader.db")
print("trade coins:", len(coins))
print("trades:", ingest.land_trades(raw / "hl_trader.db", landing))
shutil.copy(raw / "hl_audit.jsonl", landing / "audit.jsonl")
print("4h bars:", ingest.land_candles(coins, "4h", now - 75 * 86_400_000, now, landing))
# 1d bars from 2023 for BTC plus a recent listing: shows the pre-launch padding the silver layer drops
print("1d bars:", ingest.land_candles(["BTC", coins[0]], "1d", 1_672_531_200_000, now, landing))
