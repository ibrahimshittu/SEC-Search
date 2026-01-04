"""Pydantic schemas for search API requests and responses."""

from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Search request body."""

    query: str = Field(..., min_length=1, max_length=1000, description="Search query text")
    ticker: str | None = Field(
        None,
        pattern=r"^[A-Za-z]{1,5}$",
        description="Filter by company ticker symbol",
    )
    date_from: date | None = Field(None, description="Filter by start date")
    date_to: date | None = Field(None, description="Filter by end date")
    item_types: list[str] | None = Field(
        None,
        description="Filter by 8-K item types (e.g., ['1.01', '5.02'])",
    )
    limit: int = Field(10, ge=1, le=100, description="Number of results to return")
    recency_weight: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Weight for recency (0 = relevance only, 1 = recency only)",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "leadership changes CEO",
                    "ticker": "AAPL",
                    "date_from": "2023-01-01",
                    "date_to": "2025-01-01",
                    "item_types": ["5.02"],
                    "limit": 10,
                    "recency_weight": 0.5,
                }
            ]
        }
    }


class SearchResult(BaseModel):
    """Individual search result."""

    id: str = Field(..., description="Unique result ID")
    score: float = Field(..., description="Combined relevance + recency score")
    text: str = Field(..., description="Chunk text content")
    chunk_id: str = Field(..., description="Chunk identifier")
    chunk_index: int = Field(..., description="Position in original document")
    total_chunks: int = Field(..., description="Total chunks in document")
    ticker: str = Field(..., description="Company ticker symbol")
    company_name: str = Field(..., description="Company name")
    cik: str = Field(..., description="SEC CIK number")
    filing_date: str = Field(..., description="Filing date (ISO format)")
    item_types: list[str] = Field(..., description="8-K item types")
    accession_number: str = Field(..., description="SEC accession number")
    document_url: str = Field(..., description="Link to SEC EDGAR document")


class SearchResponse(BaseModel):
    """Search response with results."""

    query: str = Field(..., description="Original search query")
    total_results: int = Field(..., description="Number of results returned")
    results: list[SearchResult] = Field(..., description="Search results")


class CompanyResults(BaseModel):
    """Results for a single company in grouped search."""

    ticker: str = Field(..., description="Company ticker symbol")
    company_name: str = Field(..., description="Company name")
    result_count: int = Field(..., description="Number of results for this company")
    results: list[SearchResult] = Field(..., description="Search results for this company")


class GroupedSearchResponse(BaseModel):
    """Grouped search response with results by company."""

    query: str = Field(..., description="Original search query")
    total_companies: int = Field(..., description="Number of companies with results")
    total_results: int = Field(..., description="Total number of results")
    companies: list[CompanyResults] = Field(..., description="Results grouped by company")


class CompanyInfo(BaseModel):
    """Company information."""

    ticker: str = Field(..., description="Company ticker symbol")
    company_name: str = Field(..., description="Company name")
    cik: str = Field(..., description="SEC CIK number")


class CompaniesResponse(BaseModel):
    """List of indexed companies."""

    count: int = Field(..., description="Number of indexed companies")
    companies: list[CompanyInfo] = Field(..., description="List of companies")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    collection: str = Field(..., description="Qdrant collection name")
    points_count: int = Field(..., description="Number of indexed points")
