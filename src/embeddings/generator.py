"""Embedding generator using FastEmbed for dense and sparse vectors."""

import logging
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from src.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates dense and sparse embeddings using FastEmbed.

    Dense: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
    Sparse: prithivida/Splade_PP_en_v1 (SPLADE for keyword matching)
    """

    def __init__(
        self,
        dense_model: str | None = None,
        sparse_model: str | None = None,
    ):
        """
        Initialize embedding generators.

        Args:
            dense_model: Dense embedding model name
            sparse_model: Sparse embedding model name
        """
        settings = get_settings()

        self.dense_model_name = dense_model or settings.dense_model
        self.sparse_model_name = sparse_model or settings.sparse_model

        # Lazy-load models
        self._dense_embedder: TextEmbedding | None = None
        self._sparse_embedder: SparseTextEmbedding | None = None

        logger.info(
            f"Initialized EmbeddingGenerator with models: "
            f"dense={self.dense_model_name}, sparse={self.sparse_model_name}"
        )

    @property
    def dense_embedder(self) -> TextEmbedding:
        """Lazy-load dense embedding model."""
        if self._dense_embedder is None:
            logger.info(f"Loading dense model: {self.dense_model_name}")
            self._dense_embedder = TextEmbedding(model_name=self.dense_model_name)
        return self._dense_embedder

    @property
    def sparse_embedder(self) -> SparseTextEmbedding:
        """Lazy-load sparse embedding model."""
        if self._sparse_embedder is None:
            logger.info(f"Loading sparse model: {self.sparse_model_name}")
            self._sparse_embedder = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_embedder

    def generate_embeddings(
        self,
        texts: list[str],
        batch_size: int = 256,
        parallel: int | None = None,
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        """
        Generate both dense and sparse embeddings for texts.

        Args:
            texts: List of text strings to embed
            batch_size: Batch size for embedding generation
            parallel: Number of parallel processes (None for auto)

        Returns:
            Tuple of (dense_embeddings, sparse_vectors)
        """
        if not texts:
            return [], []

        logger.info(f"Generating embeddings for {len(texts)} texts")

        # Generate dense embeddings
        dense_embeddings = list(
            self.dense_embedder.embed(
                texts,
                batch_size=batch_size,
                parallel=parallel,
            )
        )

        # Convert numpy arrays to lists
        dense_vectors = [emb.tolist() for emb in dense_embeddings]

        # Generate sparse embeddings
        sparse_embeddings = list(
            self.sparse_embedder.embed(
                texts,
                batch_size=batch_size,
                parallel=parallel,
            )
        )

        # Convert to Qdrant SparseVector format
        sparse_vectors = [
            models.SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist(),
            )
            for emb in sparse_embeddings
        ]

        logger.info(f"Generated {len(dense_vectors)} dense and {len(sparse_vectors)} sparse embeddings")

        return dense_vectors, sparse_vectors

    def generate_query_embeddings(
        self,
        query: str,
    ) -> tuple[list[float], models.SparseVector]:
        """
        Generate embeddings for a single query.

        Args:
            query: Query text

        Returns:
            Tuple of (dense_vector, sparse_vector)
        """
        dense_vectors, sparse_vectors = self.generate_embeddings([query])
        return dense_vectors[0], sparse_vectors[0]
