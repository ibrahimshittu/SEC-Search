"""FastAPI application for SEC 8-K Hybrid Search."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers.search import router as search_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Create FastAPI app
app = FastAPI(
    title="SEC 8-K Hybrid Search API",
    description="""
    Semantic and keyword hybrid search for SEC 8-K filings.

    ## Features

    - **Hybrid Search**: Combines dense (semantic) and sparse (keyword) vectors
      using Reciprocal Rank Fusion (RRF)
    - **Recency Boosting**: Prioritizes recent filings (last 12 months)
    - **Filtering**: Filter by company, date range, and 8-K item types
    - **Grouped Results**: View results organized by company

    ## 8-K Item Types

    Common item types you can filter by:
    - `1.01` - Entry into Material Definitive Agreement
    - `2.02` - Results of Operations and Financial Condition
    - `5.02` - Departure/Election of Directors/Officers
    - `7.01` - Regulation FD Disclosure
    - `8.01` - Other Events
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(search_router)


@app.get("/")
async def root() -> dict:
    """Root endpoint with API info."""
    return {
        "name": "SEC 8-K Hybrid Search API",
        "version": "1.0.0",
        "docs": "/docs",
    }


def create_app() -> FastAPI:
    """Factory function for creating the app."""
    return app
