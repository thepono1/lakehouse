"""Spark session + table IO that works both locally (path-based Delta) and on Databricks (Unity Catalog)."""
import os
import sys

from . import config


def on_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark(driver_memory: str = "2g"):
    if on_databricks():
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # else workers take python3 from PATH, a different minor
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.master("local[2]")
        .appName("lakehouse-local")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def fqn(table: str) -> str:
    return f"{config.CATALOG}.{config.SCHEMA}.{table}"


def local_path(table: str) -> str:
    return os.path.join(config.LOCAL_DELTA, table)


def write_table(df, table: str, mode: str = "overwrite") -> None:
    if on_databricks():
        df.write.format("delta").mode(mode).option("overwriteSchema", "true").saveAsTable(fqn(table))
    else:
        df.write.format("delta").mode(mode).option("overwriteSchema", "true").save(local_path(table))


def read_table(spark, table: str):
    if on_databricks():
        return spark.read.table(fqn(table))
    return spark.read.format("delta").load(local_path(table))
