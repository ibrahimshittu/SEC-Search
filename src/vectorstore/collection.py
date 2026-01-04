"""Qdrant collection schema and configuration."""

from qdrant_client import QdrantClient, models

from src.config import get_settings

# Vector configuration constants
COLLECTION_NAME = "sec_8k_filings"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_SIZE = 384  # sentence-transformers/all-MiniLM-L6-v2


def create_collection(client: QdrantClient, collection_name: str | None = None) -> None:
    """
    Create Qdrant collection with hybrid search configuration.

    Args:
        client: Qdrant client instance
        collection_name: Optional collection name, defaults to settings value
    """
    settings = get_settings()
    name = collection_name or settings.collection_name

    # Check if collection already exists
    if client.collection_exists(name):
        print(f"Collection '{name}' already exists")
        return

    # Create collection with dual vector configuration
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=client.get_embedding_size(settings.dense_model),
                distance=models.Distance.COSINE,
                on_disk=True,
            )
        },
        sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams()},
        # Quantization reduces memory usage significantly
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True,
            )
        ),
    )

    # Create payload indexes for efficient filtering and sorting
    # Filing date index for recency sorting
    client.create_payload_index(
        collection_name=name,
        field_name="filing_date",
        field_schema=models.PayloadSchemaType.DATETIME,
    )

    # Ticker index for company filtering
    client.create_payload_index(
        collection_name=name,
        field_name="ticker",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    # CIK index for SEC identifier lookups
    client.create_payload_index(
        collection_name=name,
        field_name="cik",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    # Item types index for 8-K section filtering
    client.create_payload_index(
        collection_name=name,
        field_name="item_types",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    print(f"Collection '{name}' created successfully with indexes")


def get_qdrant_client() -> QdrantClient:
    """Get configured Qdrant client instance."""
    settings = get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )


def delete_collection(client: QdrantClient, collection_name: str | None = None) -> None:
    """
    Delete Qdrant collection.

    Args:
        client: Qdrant client instance
        collection_name: Optional collection name, defaults to settings value
    """
    settings = get_settings()
    name = collection_name or settings.collection_name

    if client.collection_exists(name):
        client.delete_collection(name)
        print(f"Collection '{name}' deleted")
    else:
        print(f"Collection '{name}' does not exist")
