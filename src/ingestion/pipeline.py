"""Orchestrates the full ingestion pipeline for SEC 8-K filings."""

import logging
from pathlib import Path

from src.config import get_settings
from src.embeddings.generator import EmbeddingGenerator
from src.ingestion.chunker import DocumentChunk, SemanticChunker
from src.ingestion.downloader import SECDownloader
from src.ingestion.parser import FilingParser, ParsedFiling
from src.vectorstore.collection import get_qdrant_client
from src.vectorstore.indexer import VectorIndexer

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Full ingestion pipeline for SEC 8-K filings.

    Orchestrates:
    1. Downloading filings from SEC
    2. Parsing SGML/HTML content
    3. Chunking documents semantically
    4. Generating embeddings (dense + sparse)
    5. Indexing in Qdrant
    """

    def __init__(
        self,
        download: bool = True,
        data_dir: Path | None = None,
    ):
        """
        Initialize the ingestion pipeline.

        Args:
            download: Whether to download filings (False to use existing)
            data_dir: Directory for filing data
        """
        settings = get_settings()

        self.download = download
        self.data_dir = data_dir or settings.data_dir

        # Initialize components
        self.downloader = SECDownloader(self.data_dir)
        self.chunker = SemanticChunker()
        self.embedding_generator = EmbeddingGenerator()

        # Initialize Qdrant client and indexer
        self.qdrant_client = get_qdrant_client()
        self.indexer = VectorIndexer(self.qdrant_client)

    def process_company(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
        batch_size: int = 50,
    ) -> int:
        """
        Process all 8-K filings for a single company.

        Args:
            ticker: Company ticker symbol
            start_date: Start date for filings
            end_date: End date for filings
            batch_size: Batch size for embedding generation

        Returns:
            Number of chunks indexed
        """
        ticker = ticker.upper()
        logger.info(f"Processing company: {ticker}")

        # Step 1: Download filings if enabled
        if self.download:
            self.downloader.download_8k_filings(ticker, start_date, end_date)

        # Step 2: Parse downloaded filings
        ticker_dir = self.data_dir / ticker
        if not ticker_dir.exists():
            logger.warning(f"No data directory for {ticker}")
            return 0

        parser = FilingParser(ticker)
        filings = self._parse_all_filings(ticker_dir, parser)

        if not filings:
            logger.warning(f"No filings parsed for {ticker}")
            return 0

        logger.info(f"Parsed {len(filings)} filings for {ticker}")

        # Step 3: Chunk documents
        chunks = self.chunker.chunk_filings(filings)

        if not chunks:
            logger.warning(f"No chunks created for {ticker}")
            return 0

        logger.info(f"Created {len(chunks)} chunks for {ticker}")

        # Step 4: Generate embeddings and index in batches
        total_indexed = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [chunk.text for chunk in batch]

            # Generate embeddings
            dense_vectors, sparse_vectors = self.embedding_generator.generate_embeddings(texts)

            # Index in Qdrant
            self.indexer.index_chunks(batch, dense_vectors, sparse_vectors)
            total_indexed += len(batch)

            logger.info(f"Indexed batch {i // batch_size + 1}, total: {total_indexed}")

        logger.info(f"Completed indexing {total_indexed} chunks for {ticker}")
        return total_indexed

    def _parse_all_filings(
        self,
        ticker_dir: Path,
        parser: FilingParser,
    ) -> list[ParsedFiling]:
        """Parse all filings in a ticker directory."""
        filings = []

        # Look for filing directories or files
        for item in ticker_dir.iterdir():
            if item.is_dir():
                # Parse directory containing filing documents
                filing = parser.parse_filing(item)
                if filing:
                    filings.append(filing)
            elif item.suffix in (".htm", ".html", ".txt"):
                # Parse individual file
                filing = parser.parse_filing(item)
                if filing:
                    filings.append(filing)

        return filings

    def process_all_companies(
        self,
        tickers: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        batch_size: int = 50,
    ) -> dict[str, int]:
        """
        Process filings for multiple companies.

        Args:
            tickers: List of company tickers (defaults to settings)
            start_date: Start date for filings
            end_date: End date for filings
            batch_size: Batch size for embedding generation

        Returns:
            Dictionary mapping tickers to chunk counts
        """
        settings = get_settings()
        companies = tickers or settings.target_companies

        results = {}

        for ticker in companies:
            try:
                count = self.process_company(
                    ticker,
                    start_date,
                    end_date,
                    batch_size,
                )
                results[ticker] = count
            except Exception as e:
                logger.error(f"Error processing {ticker}: {e}")
                results[ticker] = 0

        total = sum(results.values())
        logger.info(f"Completed processing. Total chunks indexed: {total}")

        return results
