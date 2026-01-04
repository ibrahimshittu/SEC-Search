"""Vector indexer for upserting documents to Qdrant."""

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.ingestion.chunker import DocumentChunk
from src.vectorstore.collection import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME

logger = logging.getLogger(__name__)


class VectorIndexer:
    """Handles batch indexing of document chunks to Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str | None = None,
    ):
        """
        Initialize the vector indexer.

        Args:
            client: Qdrant client instance
            collection_name: Collection name (defaults to settings)
        """
        settings = get_settings()
        self.client = client
        self.collection_name = collection_name or settings.collection_name

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[models.SparseVector],
        batch_size: int = 100,
    ) -> int:
        """
        Index document chunks with their embeddings.

        Args:
            chunks: List of document chunks
            dense_vectors: Dense embeddings for each chunk
            sparse_vectors: Sparse embeddings for each chunk
            batch_size: Batch size for upsert operations

        Returns:
            Number of points indexed
        """
        if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
            raise ValueError(
                f"Mismatched lengths: chunks={len(chunks)}, "
                f"dense={len(dense_vectors)}, sparse={len(sparse_vectors)}"
            )

        # Build points
        points = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
            point = models.PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    DENSE_VECTOR_NAME: dense,
                    SPARSE_VECTOR_NAME: sparse,
                },
                payload=chunk.to_payload(),
            )
            points.append(point)

        # Upsert in batches
        total_indexed = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            total_indexed += len(batch)

        logger.info(f"Indexed {total_indexed} points to {self.collection_name}")
        return total_indexed

    def delete_by_ticker(self, ticker: str) -> int:
        """
        Delete all points for a specific company.

        Args:
            ticker: Company ticker symbol

        Returns:
            Number of points deleted (approximate)
        """
        ticker = ticker.upper()

        # Get count before deletion
        count_before = self.client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="ticker",
                        match=models.MatchValue(value=ticker),
                    )
                ]
            ),
        ).count

        # Delete points
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="ticker",
                            match=models.MatchValue(value=ticker),
                        )
                    ]
                )
            ),
        )

        logger.info(f"Deleted {count_before} points for ticker {ticker}")
        return count_before

    def get_stats(self) -> dict[str, Any]:
        """
        Get collection statistics.

        Returns:
            Dictionary with collection stats
        """
        info = self.client.get_collection(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": str(info.status),
        }
