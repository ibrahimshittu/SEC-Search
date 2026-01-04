"""SEC 8-K filing parser for extracting text content and metadata."""

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


@dataclass
class ParsedFiling:
    """Represents a parsed SEC 8-K filing."""

    cik: str
    ticker: str
    company_name: str
    filing_date: date
    accession_number: str
    item_types: list[str]
    text_content: str
    document_url: str


class FilingParser:
    """Parser for SEC 8-K filings in SGML/HTML format."""

    # Patterns for extracting metadata
    CIK_PATTERN = re.compile(r"CENTRAL INDEX KEY:\s*(\d+)", re.IGNORECASE)
    COMPANY_PATTERN = re.compile(r"COMPANY CONFORMED NAME:\s*(.+)", re.IGNORECASE)
    FILING_DATE_PATTERN = re.compile(r"FILED AS OF DATE:\s*(\d{8})", re.IGNORECASE)
    ACCESSION_PATTERN = re.compile(r"ACCESSION NUMBER:\s*([\d-]+)", re.IGNORECASE)
    ITEM_PATTERN = re.compile(r"Item\s+(\d+\.\d+)", re.IGNORECASE)

    # SEC Edgar base URL
    SEC_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

    def __init__(self, ticker: str):
        """
        Initialize parser with company ticker.

        Args:
            ticker: Company ticker symbol
        """
        self.ticker = ticker.upper()

    def parse_filing(self, filing_path: Path) -> ParsedFiling | None:
        """
        Parse an 8-K filing from a directory or file.

        Args:
            filing_path: Path to filing directory or file

        Returns:
            ParsedFiling object or None if parsing fails
        """
        try:
            # Find the main document file
            if filing_path.is_dir():
                # Look for primary document in directory
                doc_files = list(filing_path.glob("*.htm")) + list(filing_path.glob("*.html"))
                if not doc_files:
                    doc_files = list(filing_path.glob("*.txt"))
                if not doc_files:
                    logger.warning(f"No document files found in {filing_path}")
                    return None
                main_doc = doc_files[0]
            else:
                main_doc = filing_path

            # Read the document content
            content = main_doc.read_text(encoding="utf-8", errors="ignore")

            # Extract metadata
            cik = self._extract_cik(content, filing_path)
            company_name = self._extract_company_name(content)
            filing_date = self._extract_filing_date(content, filing_path)
            accession_number = self._extract_accession_number(content, filing_path)
            item_types = self._extract_item_types(content)

            # Extract text content
            text_content = self._extract_text_content(content)

            # Build document URL
            document_url = self._build_document_url(cik, accession_number)

            return ParsedFiling(
                cik=cik,
                ticker=self.ticker,
                company_name=company_name,
                filing_date=filing_date,
                accession_number=accession_number,
                item_types=item_types,
                text_content=text_content,
                document_url=document_url,
            )

        except Exception as e:
            logger.error(f"Error parsing filing {filing_path}: {e}")
            return None

    def _extract_cik(self, content: str, filing_path: Path) -> str:
        """Extract CIK from content or path."""
        match = self.CIK_PATTERN.search(content)
        if match:
            return match.group(1).zfill(10)

        # Try to extract from path
        path_str = str(filing_path)
        cik_match = re.search(r"/(\d{10})/", path_str)
        if cik_match:
            return cik_match.group(1)

        return "0000000000"

    def _extract_company_name(self, content: str) -> str:
        """Extract company name from content."""
        match = self.COMPANY_PATTERN.search(content)
        if match:
            return match.group(1).strip()
        return "Unknown Company"

    def _extract_filing_date(self, content: str, filing_path: Path) -> date:
        """Extract filing date from content or path."""
        match = self.FILING_DATE_PATTERN.search(content)
        if match:
            date_str = match.group(1)
            return datetime.strptime(date_str, "%Y%m%d").date()

        # Try to extract from path or filename
        date_match = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", str(filing_path))
        if date_match:
            return date(
                int(date_match.group(1)),
                int(date_match.group(2)),
                int(date_match.group(3)),
            )

        return date.today()

    def _extract_accession_number(self, content: str, filing_path: Path) -> str:
        """Extract accession number from content or path."""
        match = self.ACCESSION_PATTERN.search(content)
        if match:
            return match.group(1)

        # Try to extract from path
        acc_match = re.search(r"(\d{10}-\d{2}-\d{6})", str(filing_path))
        if acc_match:
            return acc_match.group(1)

        return ""

    def _extract_item_types(self, content: str) -> list[str]:
        """Extract 8-K item types from content."""
        matches = self.ITEM_PATTERN.findall(content)
        # Deduplicate and sort
        unique_items = sorted(set(matches))
        return unique_items

    def _extract_text_content(self, content: str) -> str:
        """Extract clean text content from HTML/SGML."""
        # Parse with BeautifulSoup
        soup = BeautifulSoup(content, "lxml")

        # Remove script and style elements
        for element in soup(["script", "style", "head", "meta", "link"]):
            element.decompose()

        # Get text
        text = soup.get_text(separator=" ", strip=True)

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        return text

    def _build_document_url(self, cik: str, accession_number: str) -> str:
        """Build SEC EDGAR document URL."""
        if not accession_number:
            return ""

        # Remove dashes from accession number for URL
        acc_no_dashes = accession_number.replace("-", "")
        return f"{self.SEC_BASE_URL}/{cik}/{acc_no_dashes}/{accession_number}-index.htm"

    def parse_directory(self, directory: Path) -> list[ParsedFiling]:
        """
        Parse all 8-K filings in a directory.

        Args:
            directory: Directory containing filing subdirectories

        Returns:
            List of ParsedFiling objects
        """
        filings = []

        for item in directory.iterdir():
            if item.is_dir():
                filing = self.parse_filing(item)
                if filing:
                    filings.append(filing)

        return filings
