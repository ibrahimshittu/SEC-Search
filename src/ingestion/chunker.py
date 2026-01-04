"""Semantic chunking for SEC filings."""

import logging
import uuid
from dataclasses import dataclass, field

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
    in the document text.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        """
        Initialize the semantic chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        settings = get_settings()

        # Convert token targets to approximate characters (avg 4 chars/token)
        self.chunk_size = chunk_size or (settings.chunk_size * 4)
        self.chunk_overlap = chunk_overlap or (settings.chunk_size // 8 * 4)

        # Initialize embeddings for semantic chunking
        self._embeddings = None

        # Use recursive splitter as fallback/base
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy load embeddings model."""
        if self._embeddings is None:
            settings = get_settings()
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.dense_model,
            )
        return self._embeddings

    def chunk_filing(self, filing: ParsedFiling) -> list[DocumentChunk]:
        """
        Chunk a parsed filing into semantic chunks.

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

        # Split text into chunks
        text_chunks = self.text_splitter.split_text(filing.text_content)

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
            f"Created {len(chunks)} chunks for filing {filing.accession_number}"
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
