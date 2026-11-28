"""Vector Search setup: one endpoint and a Delta Sync index over gold_research_chunks with managed embeddings.

Run inside the workspace (notebooks/05_agent.py) or from a laptop with DATABRICKS_HOST / DATABRICKS_TOKEN in the
environment:  python -m lakehouse.agent.vector_search
Idempotent: creates what is missing, otherwise triggers a sync. NOT yet run against a real workspace."""

from .. import config, io


def ensure_index(client=None) -> dict:
    from databricks.vector_search.client import VectorSearchClient

    vsc = client or VectorSearchClient(disable_notice=True)
    names = {e["name"] for e in vsc.list_endpoints().get("endpoints", [])}
    if config.VS_ENDPOINT not in names:
        vsc.create_endpoint_and_wait(name=config.VS_ENDPOINT, endpoint_type="STANDARD")
    try:
        idx = vsc.get_index(endpoint_name=config.VS_ENDPOINT, index_name=config.VS_INDEX)
        idx.sync()  # TRIGGERED pipeline: re-embed whatever changed in the source table
        action = "synced"
    except Exception as e:  # the client raises a generic Exception when the index does not exist
        if "does not exist" not in str(e).lower() and "not found" not in str(e).lower():
            raise
        vsc.create_delta_sync_index_and_wait(
            endpoint_name=config.VS_ENDPOINT,
            index_name=config.VS_INDEX,
            source_table_name=io.fqn(config.GOLD_CHUNKS),  # needs delta.enableChangeDataFeed (corpus.write_chunks)
            primary_key="chunk_id",
            pipeline_type="TRIGGERED",
            embedding_source_column="text",
            embedding_model_endpoint_name=config.EMBEDDING_ENDPOINT,
        )
        action = "created"
    return {"endpoint": config.VS_ENDPOINT, "index": config.VS_INDEX, "action": action}


if __name__ == "__main__":
    print(ensure_index())
