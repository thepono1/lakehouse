import pytest

pytest.importorskip("pyspark")
from lakehouse import transforms as T  # noqa: E402

H = 14_400_000


def _bars(spark, coin, vols, start=0, price=100.0):
    rows = []
    for i, v in enumerate(vols):
        p = price + i
        rows.append((coin, "4h", start + i * H, start + (i + 1) * H - 1, p, p + 1, p - 1, p + 0.5, float(v), 1))
    return spark.createDataFrame(rows, "coin string, interval string, open_ms long, close_ms long, "
                                       "open double, high double, low double, close double, volume double, n_trades long")


def test_drop_padding_removes_leading_zero_volume_only(spark):
    df = _bars(spark, "NEW", [0, 0, 0, 5, 0, 7])  # trailing zero-volume bar is real, keep it
    out = T.drop_padding(df).orderBy("open_ms").collect()
    assert [r.open_ms // H for r in out] == [3, 4, 5]
    assert [r.volume for r in out] == [5.0, 0.0, 7.0]


def test_drop_padding_is_per_coin_and_drops_never_traded(spark):
    df = _bars(spark, "A", [0, 1, 1]).unionByName(_bars(spark, "B", [2, 2])).unionByName(_bars(spark, "DEAD", [0, 0]))
    out = T.drop_padding(df)
    counts = {r.coin: r["count"] for r in out.groupBy("coin").count().collect()}
    assert counts == {"A": 2, "B": 2}


def test_type_candles_casts_strings_and_dedupes(spark):
    raw = spark.createDataFrame(
        [("BTC", "1d", 1000, 2000, "1.5", "2.5", "1.0", "2.0", "10.5", 3)] * 2,
        "s string, interval string, t long, t_close long, o string, h string, l string, c string, v string, n long",
    )
    out = T.type_candles(raw).collect()
    assert len(out) == 1 and out[0].close == 2.0 and out[0].volume == 10.5


def test_features_returns_atr_and_volz(spark):
    vols = [10.0] * 19 + [10.0, 40.0]  # 21 bars; last is a spike
    df = _bars(spark, "X", vols)
    rows = T.add_features(df).orderBy("open_ms").collect()
    assert rows[0].ret is None  # no previous bar
    assert rows[1].ret == pytest.approx((101.5 / 100.5) - 1)
    assert rows[12].atr is None and rows[13].atr is not None  # needs 14 bars
    assert rows[13].atr == pytest.approx(sum(max(2.0, abs(r.high - (100.5 + i - 1)), abs(r.low - (100.5 + i - 1)))
                                             for i, r in enumerate(rows[1:14], start=1)) / 14, rel=0.2)
    assert rows[18].vol_z is None  # fewer than 20 bars
    assert rows[19].vol_z == pytest.approx(0.0) or rows[19].vol_z is None  # constant volume, std 0 -> None
    assert rows[20].vol_z > 3  # spike stands out


def test_features_do_not_leak_across_coins(spark):
    df = _bars(spark, "A", [1] * 3, price=100.0).unionByName(_bars(spark, "B", [1] * 3, price=5000.0))
    firsts = {r.coin: r.ret for r in T.add_features(df).where("bar_idx = 1").collect()}
    assert firsts == {"A": None, "B": None}


def _trades(spark, rows):
    return spark.createDataFrame(rows, "trade_id long, coin string, sleeve string, bar_interval string, entry_ms long, "
                                       "pnl_usd double, fees_usd double, notional_usd double")


def test_trade_feature_join_uses_last_completed_bar_no_lookahead(spark):
    feats = T.add_features(_bars(spark, "X", [10.0] * 30))
    # entry exactly 1ms after bar 20 closes -> bar 20 is the latest completed; bar 21 (open_ms=21H) must NOT be used
    entry = 21 * H
    tr = _trades(spark, [(1, "X", "random", "4h", entry, 1.0, 0.1, 10.0)])
    row = T.join_trade_features(tr, feats).collect()[0]
    bars = {r.close_ms: r for r in feats.collect()}
    assert row.bar_close_ms == 21 * H - 1
    assert row.bar_close_ms <= entry
    assert row.net_return == pytest.approx(0.09) and row.win == 1


def test_trade_without_prior_bar_keeps_row_with_null_features(spark):
    feats = T.add_features(_bars(spark, "X", [10.0] * 30, start=100 * H))
    tr = _trades(spark, [(1, "X", "random", "4h", 5 * H, -1.0, 0.1, 10.0), (2, "NOFEED", "random", None, 5 * H, 0.5, None, 10.0)])
    rows = {r.trade_id: r for r in T.join_trade_features(tr, feats).collect()}
    assert len(rows) == 2 and rows[1].bar_close_ms is None and rows[1].win == 0
    assert rows[2].net_pnl_usd == pytest.approx(0.5) and rows[2].interval == "4h"  # null interval defaults to 4h


def test_join_is_one_row_per_trade(spark):
    feats = T.add_features(_bars(spark, "X", [10.0] * 30))
    tr = _trades(spark, [(i, "X", "s", "4h", (10 + i) * H, 1.0, 0.0, 10.0) for i in range(5)])
    assert T.join_trade_features(tr, feats).count() == 5
