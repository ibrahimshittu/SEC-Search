"""Semantic chunking for SEC filings."""

import logging
from dataclasses import dataclass, field

from langchain_experimental.text_splitter import SemanticChunker as LangChainSemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import get_settings
from src.ingestion.parser import ParsedFiling

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of a document for vector storage."""

    chunk_id: str
    text: str
    chunk_index: int
    total_chunks: int

    # Inherited from parent filing
    cik: str
    ticker: str
    company_name: str
    filing_date: str  # ISO format
    item_types: list[str] = field(default_factory=list)
    accession_number: str = ""
    document_url: str = ""

    def to_payload(self) -> dict:
        """Convert to Qdrant payload format."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "cik": self.cik,
            "ticker": self.ticker,
            "company_name": self.company_name,
            "filing_date": f"{self.filing_date}T00:00:00Z",
            "item_types": self.item_types,
            "accession_number": self.accession_number,
            "document_url": self.document_url,
        }


class SemanticChunker:
    """
    Semantic chunker for SEC filings.

    Uses embedding-based similarity to find natural breakpoints
    in the document text. Splits at points where semantic meaning
    changes significantly.
    """

    def __init__(
        self,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 95.0,
    ):
        """
        Initialize the semantic chunker.

        Args:
            breakpoint_threshold_type: How to determine breakpoints.
                - "percentile": Break at top N percentile of distances
                - "standard_deviation": Break at distances > N std devs from mean
                - "interquartile": Break using IQR method
            breakpoint_threshold_amount: Threshold value for breakpoints.
                For percentile, use 90-95 for good results.
        """
        self.breakpoint_threshold_type = breakpoint_threshold_type
        self.breakpoint_threshold_amount = breakpoint_threshold_amount

        # Initialize embeddings and chunker lazily
        self._embeddings = None
        self._chunker = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy load embeddings model."""
        if self._embeddings is None:
            settings = get_settings()
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.dense_model,
            )
        return self._embeddings

    @property
    def chunker(self) -> LangChainSemanticChunker:
        """Lazy load semantic chunker."""
        if self._chunker is None:
            self._chunker = LangChainSemanticChunker(
                embeddings=self.embeddings,
                breakpoint_threshold_type=self.breakpoint_threshold_type,
                breakpoint_threshold_amount=self.breakpoint_threshold_amount,
            )
        return self._chunker

    def chunk_filing(self, filing: ParsedFiling) -> list[DocumentChunk]:
        """
        Chunk a parsed filing into semantic chunks.

        Uses embedding-based similarity to split at natural semantic
        boundaries in the text.

        Args:
            filing: Parsed SEC filing

        Returns:
            List of document chunks
        """
        if not filing.text_content or len(filing.text_content.strip()) == 0:
            logger.warning(
                f"Empty content for filing {filing.accession_number}"
            )
            return []

        try:
            # Use semantic chunker to split based on embedding similarity
            documents = self.chunker.create_documents([filing.text_content])
            text_chunks = [doc.page_content for doc in documents]
        except Exception as e:
            logger.warning(
                f"Semantic chunking failed for {filing.accession_number}: {e}. "
                "Text may be too short for semantic splitting."
            )
            # Fall back to treating entire text as one chunk
            text_chunks = [filing.text_content]

        if not text_chunks:
            return []

        # Create DocumentChunk objects
        chunks = []
        total_chunks = len(text_chunks)
        filing_date_str = filing.filing_date.isoformat()

        for i, text in enumerate(text_chunks):
            chunk_id = f"{filing.ticker}-{filing.accession_number}-chunk-{i}"

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                text=text,
                chunk_index=i,
                total_chunks=total_chunks,
                cik=filing.cik,
                ticker=filing.ticker,
                company_name=filing.company_name,
                filing_date=filing_date_str,
                item_types=filing.item_types,
                accession_number=filing.accession_number,
                document_url=filing.document_url,
            )
            chunks.append(chunk)

        logger.info(
            f"Created {len(chunks)} semantic chunks for filing {filing.accession_number}"
        )
        return chunks

    def chunk_filings(self, filings: list[ParsedFiling]) -> list[DocumentChunk]:
        """
        Chunk multiple filings.

        Args:
            filings: List of parsed filings

        Returns:
            List of all document chunks
        """
        all_chunks = []

        for filing in filings:
            chunks = self.chunk_filing(filing)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} total chunks from {len(filings)} filings")
        return all_chunks
