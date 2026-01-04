"""Search API router with hybrid search endpoints."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.schemas.search import (
    CompaniesResponse,
    CompanyInfo,
    CompanyResults,
    GroupedSearchResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from src.config import get_settings
from src.embeddings.generator import EmbeddingGenerator
from src.search.hybrid import HybridSearcher
from src.vectorstore.collection import get_qdrant_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["search"])


def get_searcher() -> HybridSearcher:
    """Dependency to get configured searcher."""
    client = get_qdrant_client()
    embedder = EmbeddingGenerator()
    return HybridSearcher(client=client, embedding_generator=embedder)


@router.post("/search", response_model=SearchResponse)
async def search_filings(
    request: SearchRequest,
    searcher: Annotated[HybridSearcher, Depends(get_searcher)],
) -> SearchResponse:
    """
    Search SEC 8-K filings using hybrid search.

    Combines semantic understanding (dense vectors) with keyword matching
    (sparse vectors) using RRF fusion, with results boosted by recency.

    Recent filings (within last 12 months) are prioritized based on the
    recency_weight parameter.
    """
    try:
        results = searcher.search(
            query=request.query,
            ticker=request.ticker,
            date_from=request.date_from.isoformat() if request.date_from else None,
            date_to=request.date_to.isoformat() if request.date_to else None,
            item_types=request.item_types,
            limit=request.limit,
            recency_weight=request.recency_weight,
            relevance_weight=1 - request.recency_weight,
        )

        return SearchResponse(
            query=request.query,
            total_results=len(results),
            results=[SearchResult(**r) for r in results],
        )

    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search/grouped", response_model=GroupedSearchResponse)
async def search_filings_grouped(
    request: SearchRequest,
    searcher: Annotated[HybridSearcher, Depends(get_searcher)],
    limit_per_company: Annotated[
        int,
        Query(ge=1, le=10, description="Max results per company"),
    ] = 3,
) -> GroupedSearchResponse:
    """
    Search SEC 8-K filings with results grouped by company.

    Returns results organized by company, showing which companies have
    relevant filings matching the query. Useful for competitive analysis
    and cross-company comparisons.
    """
    try:
        grouped = searcher.search_grouped(
            query=request.query,
            ticker=request.ticker,
            date_from=request.date_from.isoformat() if request.date_from else None,
            date_to=request.date_to.isoformat() if request.date_to else None,
            item_types=request.item_types,
            limit_per_company=limit_per_company,
            total_limit=request.limit * 5,  # Fetch more to ensure coverage
            recency_weight=request.recency_weight,
            relevance_weight=1 - request.recency_weight,
        )

        companies = []
        total_results = 0

        for ticker, results in grouped.items():
            if results:
                company_name = results[0].get("company_name", "")
                companies.append(
                    CompanyResults(
                        ticker=ticker,
                        company_name=company_name,
                        result_count=len(results),
                        results=[SearchResult(**r) for r in results],
                    )
                )
                total_results += len(results)

        # Sort by result count (most relevant companies first)
        companies.sort(key=lambda c: c.result_count, reverse=True)

        return GroupedSearchResponse(
            query=request.query,
            total_companies=len(companies),
            total_results=total_results,
            companies=companies,
        )

    except Exception as e:
        logger.error(f"Grouped search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/companies", response_model=CompaniesResponse)
async def list_companies(
    searcher: Annotated[HybridSearcher, Depends(get_searcher)],
) -> CompaniesResponse:
    """List all companies with indexed 8-K filings."""
    try:
        companies = searcher.get_companies()

        return CompaniesResponse(
            count=len(companies),
            companies=[CompanyInfo(**c) for c in companies],
        )

    except Exception as e:
        logger.error(f"List companies error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API and Qdrant connection health."""
    try:
        settings = get_settings()
        client = get_qdrant_client()

        if not client.collection_exists(settings.collection_name):
            return HealthResponse(
                status="unhealthy",
                collection=settings.collection_name,
                points_count=0,
            )

        info = client.get_collection(settings.collection_name)

        return HealthResponse(
            status="healthy",
            collection=settings.collection_name,
            points_count=info.points_count or 0,
        )

    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=503, detail=str(e))
