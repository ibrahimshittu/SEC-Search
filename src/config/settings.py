"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant Cloud Configuration
    qdrant_url: str
    qdrant_api_key: str
    collection_name: str = "sec_8k_filings"

    # Embedding Models
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    sparse_model: str = "prithivida/Splade_PP_en_v1"
    dense_vector_size: int = 384  # MiniLM-L6-v2 output dimension

    # Chunking Configuration
    chunk_size: int = 512  # Target tokens per chunk
    breakpoint_percentile: float = 95.0  # Semantic chunker threshold

    # Ingestion Settings
    data_dir: Path = Path("./data/filings")
    filing_start_date: str = "2022-01-01"
    filing_end_date: str = "2025-01-01"

    # Search Settings
    default_limit: int = 10
    prefetch_limit: int = 100
    relevance_weight: float = 0.5
    recency_weight: float = 0.5
    recency_scale_days: int = 365  # 12-month decay

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Target Companies (tickers)
    target_companies: list[str] = [
        # FAANG + Competitors
        "AAPL",
        "AMZN",
        "META",
        "NFLX",
        "GOOGL",
        "WMT",
        "SHOP",
        "SNAP",
        "PINS",
        "DIS",
        "WBD",
        "MSFT",
        "BIDU",
        # Additional Tech
        "CRM",
        "NVDA",
        "AMD",
        "INTC",
        "SNOW",
        "MDB",
        "BB",
        "CRWD",
        "PANW",
        # Medical Devices
        "SIBN",
        "MDT",
        "SYK",
        "NUVA",
        # Consumer/Retail
        "RL",
        "PVH",
        "TPR",
        "CPRI",
        # Food & Beverage
        "IVFH",
        "USFD",
        "SYY",
        # Digital Media/Holdings
        "ONFO",
        "DMS",
    ]


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
