#!/usr/bin/env python3
"""CLI script for ingesting SEC 8-K filings into Qdrant."""

import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer

from src.config import get_settings
from src.ingestion.pipeline import IngestionPipeline
from src.vectorstore.collection import create_collection, get_qdrant_client

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = typer.Typer(help="SEC 8-K filing ingestion CLI")


@app.command()
def ingest(
    tickers: list[str] = typer.Option(
        None,
        "--ticker",
        "-t",
        help="Company tickers to process (can specify multiple)",
    ),
    start_date: str = typer.Option(
        None,
        "--start",
        "-s",
        help="Start date (YYYY-MM-DD)",
    ),
    end_date: str = typer.Option(
        None,
        "--end",
        "-e",
        help="End date (YYYY-MM-DD)",
    ),
    batch_size: int = typer.Option(
        50,
        "--batch",
        "-b",
        help="Batch size for embedding generation",
    ),
    skip_download: bool = typer.Option(
        False,
        "--skip-download",
        help="Skip downloading, use existing files",
    ),
    setup_collection: bool = typer.Option(
        True,
        "--setup/--no-setup",
        help="Create collection if it doesn't exist",
    ),
) -> None:
    """
    Ingest SEC 8-K filings into Qdrant.

    Downloads filings, parses content, generates embeddings, and indexes
    in Qdrant for hybrid search.

    Examples:

        # Ingest all configured companies
        python scripts/ingest.py

        # Ingest specific companies
        python scripts/ingest.py -t AAPL -t MSFT -t GOOGL

        # Ingest with date range
        python scripts/ingest.py -t AAPL --start 2023-01-01 --end 2024-01-01

        # Use existing downloaded files
        python scripts/ingest.py --skip-download
    """
    settings = get_settings()

    # Setup collection if needed
    if setup_collection:
        client = get_qdrant_client()
        create_collection(client)

    # Initialize pipeline
    pipeline = IngestionPipeline(download=not skip_download)

    # Get tickers to process
    companies = tickers if tickers else settings.target_companies

    typer.echo(f"Processing {len(companies)} companies...")
    typer.echo(f"Date range: {start_date or settings.filing_start_date} to {end_date or settings.filing_end_date}")

    # Process each company
    results = pipeline.process_all_companies(
        tickers=companies,
        start_date=start_date,
        end_date=end_date,
        batch_size=batch_size,
    )

    # Print summary
    typer.echo("\n--- Ingestion Summary ---")
    total = 0
    for ticker, count in results.items():
        typer.echo(f"  {ticker}: {count} chunks")
        total += count

    typer.echo(f"\nTotal chunks indexed: {total}")
    typer.echo("Ingestion complete!")


@app.command()
def single(
    ticker: str = typer.Argument(..., help="Company ticker to process"),
    start_date: str = typer.Option(None, "--start", "-s", help="Start date"),
    end_date: str = typer.Option(None, "--end", "-e", help="End date"),
    batch_size: int = typer.Option(50, "--batch", "-b", help="Batch size"),
    skip_download: bool = typer.Option(False, "--skip-download", help="Skip download"),
) -> None:
    """Ingest filings for a single company."""
    client = get_qdrant_client()
    create_collection(client)

    pipeline = IngestionPipeline(download=not skip_download)

    typer.echo(f"Processing {ticker}...")

    count = pipeline.process_company(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        batch_size=batch_size,
    )

    typer.echo(f"Indexed {count} chunks for {ticker}")


@app.command()
def list_companies() -> None:
    """List all configured target companies."""
    settings = get_settings()

    typer.echo("Target companies:")
    for ticker in settings.target_companies:
        typer.echo(f"  - {ticker}")

    typer.echo(f"\nTotal: {len(settings.target_companies)} companies")


def main() -> None:
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
