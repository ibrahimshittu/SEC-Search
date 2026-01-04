"""Hybrid search with RRF fusion and recency boosting."""

import logging
from datetime import datetime, timezone
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.embeddings.generator import EmbeddingGenerator
from src.vectorstore.collection import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME

logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    Hybrid search combining dense and sparse vectors with recency boosting.

    Uses RRF (Reciprocal Rank Fusion) to combine semantic and keyword search,
    then applies exponential decay rescoring to prioritize recent documents.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str | None = None,
        embedding_generator: EmbeddingGenerator | None = None,
    ):
        """
        Initialize the hybrid searcher.

        Args:
            client: Qdrant client instance
            collection_name: Collection name (defaults to settings)
            embedding_generator: Embedding generator instance
        """
        settings = get_settings()
        self.client = client
        self.collection_name = collection_name or settings.collection_name
        self.embedder = embedding_generator or EmbeddingGenerator()

    def search(
        self,
        query: str,
        ticker: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        item_types: list[str] | None = None,
        limit: int = 10,
        prefetch_limit: int = 100,
        relevance_weight: float | None = None,
        recency_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Perform hybrid search with recency boosting.

        Args:
            query: Search query text
            ticker: Filter by company ticker
            date_from: Filter by start date (YYYY-MM-DD)
            date_to: Filter by end date (YYYY-MM-DD)
            item_types: Filter by 8-K item types
            limit: Number of results to return
            prefetch_limit: Number of results to prefetch before rescoring
            relevance_weight: Weight for relevance score (0-1)
            recency_weight: Weight for recency score (0-1)

        Returns:
            List of search results with scores and payloads
        """
        settings = get_settings()

        rel_weight = relevance_weight if relevance_weight is not None else settings.relevance_weight
        rec_weight = recency_weight if recency_weight is not None else settings.recency_weight

        # Generate query embeddings
        dense_vector, sparse_vector = self.embedder.generate_query_embeddings(query)

        # Build filters
        filter_conditions = self._build_filters(ticker, date_from, date_to, item_types)

        # Current timestamp for decay calculation
        now = datetime.now(timezone.utc).isoformat()

        # Recency scale in seconds (365 days)
        recency_scale = settings.recency_scale_days * 24 * 60 * 60

        # Two-stage query: Hybrid fusion -> Recency rescoring
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                # First stage: Hybrid search with RRF
                models.Prefetch(
                    prefetch=[
                        models.Prefetch(
                            query=dense_vector,
                            using=DENSE_VECTOR_NAME,
                            limit=prefetch_limit,
                            filter=filter_conditions,
                        ),
                        models.Prefetch(
                            query=sparse_vector,
                            using=SPARSE_VECTOR_NAME,
                            limit=prefetch_limit,
                            filter=filter_conditions,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=prefetch_limit,
                )
            ],
            # Second stage: Rescore with recency boost
            query=models.FormulaQuery(
                formula=models.SumExpression(
                    sum=[
                        # Weighted relevance score
                        models.MultExpression(mult=[rel_weight, "$score"]),
                        # Weighted recency boost using exp_decay
                        models.MultExpression(
                            mult=[
                                rec_weight,
                                models.ExpDecayExpression(
                                    exp_decay=models.DecayParamsExpression(
                                        x=models.DatetimeKeyExpression(
                                            datetime_key="filing_date"
                                        ),
                                        target=models.DatetimeExpression(datetime=now),
                                        scale=recency_scale,
                                        midpoint=0.5,
                                    )
                                ),
                            ]
                        ),
                    ]
                )
            ),
            limit=limit,
            with_payload=True,
        )

        return self._format_results(results.points)

    def search_grouped(
        self,
        query: str,
        ticker: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        item_types: list[str] | None = None,
        limit_per_company: int = 3,
        total_limit: int = 50,
        relevance_weight: float | None = None,
        recency_weight: float | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Perform hybrid search with results grouped by company.

        Args:
            query: Search query text
            ticker: Filter by company ticker (None for all companies)
            date_from: Filter by start date (YYYY-MM-DD)
            date_to: Filter by end date (YYYY-MM-DD)
            item_types: Filter by 8-K item types
            limit_per_company: Max results per company
            total_limit: Max total results to fetch
            relevance_weight: Weight for relevance score (0-1)
            recency_weight: Weight for recency score (0-1)

        Returns:
            Dictionary mapping company tickers to their results
        """
        # Get more results for grouping
        results = self.search(
            query=query,
            ticker=ticker,
            date_from=date_from,
            date_to=date_to,
            item_types=item_types,
            limit=total_limit,
            relevance_weight=relevance_weight,
            recency_weight=recency_weight,
        )

        # Group by company
        grouped: dict[str, list[dict[str, Any]]] = {}

        for result in results:
            company = result.get("ticker", "Unknown")
            if company not in grouped:
                grouped[company] = []

            if len(grouped[company]) < limit_per_company:
                grouped[company].append(result)

        return grouped

    def _build_filters(
        self,
        ticker: str | None,
        date_from: str | None,
        date_to: str | None,
        item_types: list[str] | None,
    ) -> models.Filter | None:
        """Build Qdrant filter conditions."""
        conditions = []

        if ticker:
            conditions.append(
                models.FieldCondition(
                    key="ticker",
                    match=models.MatchValue(value=ticker.upper()),
                )
            )

        if date_from or date_to:
            conditions.append(
                models.FieldCondition(
                    key="filing_date",
                    range=models.DatetimeRange(
                        gte=f"{date_from}T00:00:00Z" if date_from else None,
                        lte=f"{date_to}T23:59:59Z" if date_to else None,
                    ),
                )
            )

        if item_types:
            conditions.append(
                models.FieldCondition(
                    key="item_types",
                    match=models.MatchAny(any=item_types),
                )
            )

        if conditions:
            return models.Filter(must=conditions)
        return None

    def _format_results(self, points: list) -> list[dict[str, Any]]:
        """Format Qdrant points as search results."""
        results = []

        for point in points:
            payload = point.payload or {}
            result = {
                "id": str(point.id),
                "score": point.score,
                "text": payload.get("text", ""),
                "chunk_id": payload.get("chunk_id", ""),
                "chunk_index": payload.get("chunk_index", 0),
                "total_chunks": payload.get("total_chunks", 0),
                "ticker": payload.get("ticker", ""),
                "company_name": payload.get("company_name", ""),
                "cik": payload.get("cik", ""),
                "filing_date": payload.get("filing_date", ""),
                "item_types": payload.get("item_types", []),
                "accession_number": payload.get("accession_number", ""),
                "document_url": payload.get("document_url", ""),
            }
            results.append(result)

        return results

    def get_companies(self) -> list[dict[str, Any]]:
        """
        Get list of all companies with indexed filings.

        Returns:
            List of company info dicts
        """
        # Use scroll to get unique tickers
        companies = {}

        scroll_result = self.client.scroll(
            collection_name=self.collection_name,
            limit=1000,
            with_payload=["ticker", "company_name", "cik"],
        )

        for point in scroll_result[0]:
            payload = point.payload or {}
            ticker = payload.get("ticker")
            if ticker and ticker not in companies:
                companies[ticker] = {
                    "ticker": ticker,
                    "company_name": payload.get("company_name", ""),
                    "cik": payload.get("cik", ""),
                }

        return list(companies.values())
