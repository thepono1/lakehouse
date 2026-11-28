"""Medallion stages. Each takes a SparkSession and reads/writes tables through io.py."""
import json
import math
import os
import tempfile

from pyspark.sql import functions as F

from . import config, gate, io, transforms


def _landing(name: str) -> str:
    return os.path.join(config.LANDING, name)


def bronze(spark) -> dict:
    """Raw as landed, plus lineage columns. No cleaning: bronze is the replayable source of truth."""
    out = {}
    for table, pattern in (
        (config.BRONZE_CANDLES, "candles_*.jsonl"),
        (config.BRONZE_TRADES, "trades.jsonl"),
        (config.BRONZE_AUDIT, "audit.jsonl"),
    ):
        df = spark.read.json(_landing(pattern)).withColumn("_source_file", F.col("_metadata.file_path"))
        df = df.withColumn("_bronze_ts", F.current_timestamp())
        io.write_table(df, table)
        out[table] = df.count()
    return out


def silver(spark) -> dict:
    candles = transforms.drop_padding(transforms.type_candles(io.read_table(spark, config.BRONZE_CANDLES)))
    trades = transforms.type_trades(io.read_table(spark, config.BRONZE_TRADES))
    io.write_table(candles, config.SILVER_CANDLES)
    io.write_table(trades, config.SILVER_TRADES)
    return {config.SILVER_CANDLES: candles.count(), config.SILVER_TRADES: trades.count()}


def gold(spark) -> dict:
    feats = transforms.add_features(io.read_table(spark, config.SILVER_CANDLES))
    io.write_table(feats, config.GOLD_FEATURES)
    outcomes = transforms.join_trade_features(io.read_table(spark, config.SILVER_TRADES), feats)
    io.write_table(outcomes, config.GOLD_OUTCOMES)
    return {config.GOLD_FEATURES: feats.count(), config.GOLD_OUTCOMES: outcomes.count()}


def gate_runs(spark, experiment: str = "lakehouse-hl-gates", tracking_uri: str | None = None) -> list[dict]:
    """One MLflow run per sleeve, plus one pooled run, each judged by the same four-gate rule as quant_v4."""
    import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif not io.on_databricks():
        mlflow.set_tracking_uri("file:./mlruns")
    else:  # serverless hides spark.mlflow.* confs, so name both URIs explicitly
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment if not io.on_databricks() else f"/Shared/{experiment}")

    pdf = io.read_table(spark, config.GOLD_OUTCOMES).select(
        "trade_id", "sleeve", "coin", "side", "net_return", "net_pnl_usd", "bar_atr_pct", "bar_vol_z", "close_reason"
    ).toPandas()
    groups = {s: g for s, g in pdf.groupby("sleeve")}
    # Deflation must count every strategy variant we looked at, not just the one we report.
    per_sleeve_sr = []
    for g in groups.values():
        m = gate.moments(g["net_return"].dropna().tolist())
        if m["std"]:
            per_sleeve_sr.append(m["mean"] / m["std"])
    n_trials = max(len(groups), 1)
    sr_var = (
        sum((x - sum(per_sleeve_sr) / len(per_sleeve_sr)) ** 2 for x in per_sleeve_sr) / (len(per_sleeve_sr) - 1)
        if len(per_sleeve_sr) > 1 else 0.0
    )

    results = []
    for name, g in [*groups.items(), ("ALL", pdf)]:
        rets = g["net_return"].dropna().tolist()
        metrics = gate.metrics_from_returns(rets, n_trials=n_trials, sr_var=sr_var)
        passed, gates = gate.evaluate(metrics)
        with mlflow.start_run(run_name=f"gate-{name}"):
            mlflow.log_params({
                "sleeve": name, "n_trials_deflated": n_trials, "sr_var_across_sleeves": round(sr_var, 6),
                "alpha_t_definition": "t-stat of mean net per-trade return vs 0 (no factor data)",
                "gold_table": io.fqn(config.GOLD_OUTCOMES),
            })
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and not math.isnan(float(v))})
            mlflow.log_metric("gate_passed", int(passed))
            mlflow.set_tag("verdict", "PASS" if passed else "FAIL")
            with tempfile.TemporaryDirectory() as d:
                vp = os.path.join(d, "verdict.json")
                with open(vp, "w") as f:
                    json.dump({"sleeve": name, "passed": passed, "metrics": metrics,
                               "gates": [vars(x) for x in gates]}, f, indent=2, default=str)
                mlflow.log_artifact(vp)
                cp = os.path.join(d, "trades.csv")
                g.to_csv(cp, index=False)
                mlflow.log_artifact(cp)
        results.append({"sleeve": name, "passed": passed, **metrics})
    return results
