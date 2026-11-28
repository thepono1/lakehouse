"""Pure PySpark transforms (DataFrame in, DataFrame out). No IO, so they are unit-testable and
identical on a laptop and on Databricks."""
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ATR_N = 14
VOL_Z_N = 20


def type_candles(bronze: DataFrame) -> DataFrame:
    """Bronze keeps HL's raw strings. Silver casts them: t/t_close (HL's T, renamed at landing) are epoch ms, o/h/l/c/v are decimal strings."""
    return (
        bronze.select(
            F.col("s").alias("coin"),  # HL's symbol field
            F.col("interval"),
            F.col("t").cast("long").alias("open_ms"),
            F.col("t_close").cast("long").alias("close_ms"),
            F.col("o").cast("double").alias("open"),
            F.col("h").cast("double").alias("high"),
            F.col("l").cast("double").alias("low"),
            F.col("c").cast("double").alias("close"),
            F.col("v").cast("double").alias("volume"),
            F.col("n").cast("long").alias("n_trades"),
        )
        .withColumn("open_ts", (F.col("open_ms") / 1000).cast("timestamp"))
        .dropDuplicates(["coin", "interval", "open_ms"])
    )


def drop_padding(candles: DataFrame) -> DataFrame:
    """HL candleSnapshot returns zero-volume padding bars before a coin's real launch.
    Per (coin, interval) keep only bars at or after the first bar with volume > 0.
    Zero-volume bars AFTER launch are real (illiquid) and are kept."""
    first_real = (
        candles.where(F.col("volume") > 0)
        .groupBy("coin", "interval")
        .agg(F.min("open_ms").alias("first_real_ms"))
    )
    return (
        candles.join(first_real, ["coin", "interval"], "inner")  # coins with no volume at all vanish
        .where(F.col("open_ms") >= F.col("first_real_ms"))
        .drop("first_real_ms")
    )


def add_features(candles: DataFrame) -> DataFrame:
    """Returns, ATR(14) and 20-bar volume z-score, computed per (coin, interval) in time order.
    Every feature at bar t uses bars <= t only (no lookahead)."""
    w = Window.partitionBy("coin", "interval").orderBy("open_ms")
    prev_close = F.lag("close").over(w)
    tr = F.greatest(
        F.col("high") - F.col("low"),
        F.abs(F.col("high") - prev_close),
        F.abs(F.col("low") - prev_close),
    )
    w_atr = w.rowsBetween(-(ATR_N - 1), 0)
    w_vol = w.rowsBetween(-(VOL_Z_N - 1), 0)
    df = (
        candles.withColumn("ret", F.col("close") / prev_close - 1)
        .withColumn("log_ret", F.log(F.col("close") / prev_close))
        .withColumn("tr", tr)
        .withColumn("bar_idx", F.row_number().over(w))
    )
    df = (
        df.withColumn("atr", F.when(F.col("bar_idx") >= ATR_N, F.avg("tr").over(w_atr)))
        .withColumn("atr_pct", F.col("atr") / F.col("close"))
        .withColumn("vol_mean", F.avg("volume").over(w_vol))
        .withColumn("vol_std", F.stddev_samp("volume").over(w_vol))
        .withColumn(
            "vol_z",
            F.when(
                (F.col("bar_idx") >= VOL_Z_N) & (F.col("vol_std") > 0),
                (F.col("volume") - F.col("vol_mean")) / F.col("vol_std"),
            ),
        )
        .drop("vol_mean", "vol_std", "tr")
    )
    return df


def type_trades(bronze: DataFrame) -> DataFrame:
    """Closed, real-money (dry_run = 0) trades with entry features parsed from the JSON blob."""
    feat = F.from_json(
        F.col("features"),
        "atr_pct double, day_volume_usd double, funding double, hour_utc int, params map<string,string>",
    )
    return (
        bronze.where((F.col("status") == "closed") & (F.col("dry_run") == 0))
        .withColumn("entry_at", F.to_timestamp("entry_ts"))
        .withColumn("exit_at", F.to_timestamp("exit_ts"))
        .withColumn("entry_ms", (F.unix_timestamp("entry_at") * 1000).cast("long"))
        .withColumn("f", feat)
        .select(
            F.col("id").alias("trade_id"), "coin", "sleeve", "side", "entry_at", "exit_at", "entry_ms",
            "entry_px", "exit_px", "notional_usd", "pnl_usd", "fees_usd", "close_reason",
            F.col("f.atr_pct").alias("entry_atr_pct"),
            F.col("f.day_volume_usd").alias("entry_day_volume_usd"),
            F.col("f.funding").alias("entry_funding"),
            F.col("f.hour_utc").alias("entry_hour_utc"),
            F.col("f.params").getItem("interval").alias("bar_interval"),
        )
    )


def join_trade_features(trades: DataFrame, features: DataFrame, default_interval: str = "4h") -> DataFrame:
    """As-of join: each trade gets the features of the latest COMPLETED bar that closed at or before entry
    (close_ms <= entry_ms), so a trade never sees the bar it entered inside. Then derive the outcome."""
    t = trades.withColumn("interval", F.coalesce(F.col("bar_interval"), F.lit(default_interval)))
    f = features.select(
        F.col("coin").alias("f_coin"), F.col("interval").alias("f_interval"),
        F.col("close_ms").alias("bar_close_ms"),
        F.col("ret").alias("bar_ret"), F.col("atr_pct").alias("bar_atr_pct"), F.col("vol_z").alias("bar_vol_z"),
    )
    cond = (t["coin"] == f["f_coin"]) & (t["interval"] == f["f_interval"]) & (f["bar_close_ms"] <= t["entry_ms"])
    joined = t.join(f, cond, "left").drop("f_coin", "f_interval")
    w = Window.partitionBy("trade_id").orderBy(F.col("bar_close_ms").desc_nulls_last())
    best = joined.withColumn("_rn", F.row_number().over(w)).where(F.col("_rn") == 1).drop("_rn")
    return (
        best.withColumn("net_pnl_usd", F.col("pnl_usd") - F.coalesce(F.col("fees_usd"), F.lit(0.0)))
        .withColumn("net_return", F.col("net_pnl_usd") / F.col("notional_usd"))
        .withColumn("win", (F.col("net_pnl_usd") > 0).cast("int"))
    )
