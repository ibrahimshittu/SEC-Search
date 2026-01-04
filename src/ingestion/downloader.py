"""SEC filing downloader using Datamule."""

import logging
import os
import ssl
import tarfile
from pathlib import Path

import certifi
from datamule import Portfolio

from src.config import get_settings

# Fix SSL certificate verification on macOS
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

logger = logging.getLogger(__name__)


class SECDownloader:
    """Downloads SEC 8-K filings using Datamule library."""

    def __init__(self, output_dir: Path | None = None):
        """
        Initialize the downloader.

        Args:
            output_dir: Directory to store downloaded filings
        """
        settings = get_settings()
        self.output_dir = output_dir or settings.data_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_8k_filings(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[Path]:
        """
        Download 8-K filings for a company within date range.

        Args:
            ticker: Company ticker symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            List of paths to downloaded filing directories
        """
        settings = get_settings()
        start = start_date or settings.filing_start_date
        end = end_date or settings.filing_end_date

        logger.info(f"Downloading 8-K filings for {ticker} from {start} to {end}")

        # Create ticker-specific output directory
        ticker_dir = self.output_dir / ticker.upper()
        ticker_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Initialize Portfolio with output directory
            portfolio = Portfolio(str(ticker_dir))

            # Download 8-K filings
            portfolio.download_submissions(
                ticker=ticker.upper(),
                submission_type="8-K",
                filing_date=(start, end),
            )

            # Extract tar files if present
            self._extract_tar_files(ticker_dir)

            # Find all downloaded filing directories/files
            # Look for HTML/HTM files which contain the actual filings
            filing_paths = list(ticker_dir.glob("**/*.htm")) + list(ticker_dir.glob("**/*.html"))
            if not filing_paths:
                # Also check for txt files
                filing_paths = list(ticker_dir.glob("**/*.txt"))

            logger.info(f"Downloaded {len(filing_paths)} 8-K filings for {ticker}")

            return filing_paths

        except Exception as e:
            logger.error(f"Error downloading filings for {ticker}: {e}")
            raise

    def download_all_companies(
        self,
        tickers: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, list[Path]]:
        """
        Download 8-K filings for multiple companies.

        Args:
            tickers: List of ticker symbols (defaults to settings)
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            Dictionary mapping tickers to lists of filing paths
        """
        settings = get_settings()
        companies = tickers or settings.target_companies

        results: dict[str, list[Path]] = {}

        for ticker in companies:
            try:
                paths = self.download_8k_filings(ticker, start_date, end_date)
                results[ticker] = paths
            except Exception as e:
                logger.error(f"Failed to download filings for {ticker}: {e}")
                results[ticker] = []

        return results

    def _extract_tar_files(self, directory: Path) -> None:
        """Extract all tar files in a directory."""
        tar_files = list(directory.glob("*.tar"))

        for tar_path in tar_files:
            try:
                with tarfile.open(tar_path, "r") as tar:
                    tar.extractall(path=directory)
                logger.info(f"Extracted {tar_path.name}")
                # Remove tar file after extraction
                tar_path.unlink()
            except Exception as e:
                logger.error(f"Error extracting {tar_path}: {e}")
