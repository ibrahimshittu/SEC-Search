"""SEC 8-K filing parser for extracting text content and metadata."""

import json
import logging
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

# Suppress XML parsed as HTML warning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

logger = logging.getLogger(__name__)

# Mapping from item descriptions to item numbers
ITEM_DESCRIPTION_TO_NUMBER = {
    "entry into a material definitive agreement": "1.01",
    "termination of a material definitive agreement": "1.02",
    "bankruptcy or receivership": "1.03",
    "mine safety": "1.04",
    "completion of acquisition or disposition of assets": "2.01",
    "results of operations and financial condition": "2.02",
    "creation of a direct financial obligation": "2.03",
    "triggering events that accelerate": "2.04",
    "cost associated with exit": "2.05",
    "costs associated with exit or disposal activities": "2.05",
    "material impairments": "2.06",
    "notice of delisting": "3.01",
    "unregistered sales of equity securities": "3.02",
    "material modification to rights": "3.03",
    "changes in registrant's certifying accountant": "4.01",
    "non-reliance on previously issued financial statements": "4.02",
    "changes in control of registrant": "5.01",
    "departure of directors or certain officers": "5.02",
    "election of directors": "5.02",
    "amendments to articles of incorporation or bylaws": "5.03",
    "temporary suspension of trading": "5.04",
    "amendment to registrant's code of ethics": "5.05",
    "change in shell company status": "5.06",
    "submission of matters to a vote": "5.07",
    "shareholder director nominations": "5.08",
    "abs informational and computational material": "6.01",
    "change of servicer or trustee": "6.02",
    "change in credit enhancement": "6.03",
    "failure to make a required distribution": "6.04",
    "securities act updating disclosure": "6.05",
    "regulation fd disclosure": "7.01",
    "other events": "8.01",
    "financial statements and exhibits": "9.01",
}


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
            # Handle directory vs file
            if filing_path.is_dir():
                filing_dir = filing_path
            else:
                filing_dir = filing_path.parent

            # Try to load metadata.json first (Datamule format)
            metadata = self._load_metadata_json(filing_dir)

            # Find the main document file for text content
            doc_files = list(filing_dir.glob("*.htm")) + list(filing_dir.glob("*.html"))
            if not doc_files:
                doc_files = list(filing_dir.glob("*.txt"))
            if not doc_files:
                logger.warning(f"No document files found in {filing_dir}")
                return None

            # Get the primary 8-K document (prefer files matching the ticker)
            main_doc = self._find_primary_document(doc_files, metadata)

            # Read the document content
            content = main_doc.read_text(encoding="utf-8", errors="ignore")

            # Extract metadata (prefer metadata.json, fall back to content parsing)
            if metadata:
                cik = metadata.get("filer", {}).get("company-data", {}).get("cik", "").lstrip("0").zfill(10)
                company_name = metadata.get("filer", {}).get("company-data", {}).get("conformed-name", "Unknown Company")
                filing_date = self._parse_date_string(metadata.get("filing-date", ""))
                accession_number = metadata.get("accession-number", "")
                item_types = self._extract_items_from_metadata(metadata, content)
            else:
                cik = self._extract_cik(content, filing_path)
                company_name = self._extract_company_name(content)
                filing_date = self._extract_filing_date(content, filing_path)
                accession_number = self._extract_accession_number(content, filing_path)
                item_types = self._extract_item_types(content)

            # Extract text content from main 8-K document only
            text_content = self._extract_all_text_content(filing_dir, metadata)

            # Get the main document filename for URL
            main_filename = self._get_main_filename(metadata, main_doc)

            # Build document URL
            document_url = self._build_document_url(cik, accession_number, main_filename)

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

    def _load_metadata_json(self, filing_dir: Path) -> dict | None:
        """Load metadata.json if present in filing directory."""
        metadata_path = filing_dir / "metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load metadata.json: {e}")
        return None

    def _parse_date_string(self, date_str: str) -> date:
        """Parse date string in YYYYMMDD format."""
        if not date_str or len(date_str) != 8:
            return date.today()
        try:
            return datetime.strptime(date_str, "%Y%m%d").date()
        except ValueError:
            return date.today()

    def _extract_items_from_metadata(self, metadata: dict, content: str) -> list[str]:
        """Extract item types from metadata, handling both formats."""
        # Try "items" field first (numeric codes like ["2.02", "9.01"])
        items = metadata.get("items", [])
        if items:
            return items

        # Try "item-information" field (text descriptions)
        item_info = metadata.get("item-information", [])
        if item_info:
            extracted = []
            for desc in item_info:
                desc_lower = desc.lower().strip()
                for key, value in ITEM_DESCRIPTION_TO_NUMBER.items():
                    if key in desc_lower:
                        if value not in extracted:
                            extracted.append(value)
                        break
            if extracted:
                return sorted(extracted)

        # Fall back to extracting from document content
        return self._extract_item_types(content)

    def _find_primary_document(self, doc_files: list[Path], metadata: dict | None) -> Path:
        """Find the primary 8-K document from the list of files."""
        if metadata and "documents" in metadata:
            # Look for the main 8-K document in metadata
            for doc in metadata["documents"]:
                if doc.get("type") == "8-K":
                    filename = doc.get("filename", "")
                    for doc_file in doc_files:
                        if doc_file.name == filename:
                            return doc_file

        # Fall back to first .htm file that's not an exhibit
        for doc_file in doc_files:
            name_lower = doc_file.name.lower()
            if not name_lower.startswith(("ex", "r1", "financial", "metalinks")):
                return doc_file

        return doc_files[0]

    def _get_main_filename(self, metadata: dict | None, main_doc: Path) -> str:
        """Get the main 8-K document filename."""
        if metadata and "documents" in metadata:
            for doc in metadata["documents"]:
                if doc.get("type") == "8-K":
                    return doc.get("filename", main_doc.name)
        return main_doc.name

    def _extract_all_text_content(self, filing_dir: Path, metadata: dict | None) -> str:
        """Extract text from the main 8-K document only (no exhibits)."""
        all_text = []

        if metadata and "documents" in metadata:
            # Extract from 8-K document only (no exhibits)
            for doc in metadata["documents"]:
                doc_type = doc.get("type", "")
                if doc_type == "8-K":
                    filename = doc.get("filename", "")
                    doc_path = filing_dir / filename
                    if doc_path.exists():
                        try:
                            content = doc_path.read_text(encoding="utf-8", errors="ignore")
                            text = self._extract_text_content(content)
                            if text:
                                all_text.append(text)
                        except Exception as e:
                            logger.warning(f"Failed to read {doc_path}: {e}")
                # Commented out: exhibit extraction
                # if doc_type in ("EX-99.1", "EX-99.2", "EX-99.3"):
                #     filename = doc.get("filename", "")
                #     doc_path = filing_dir / filename
                #     if doc_path.exists():
                #         try:
                #             content = doc_path.read_text(encoding="utf-8", errors="ignore")
                #             text = self._extract_text_content(content)
                #             if text:
                #                 all_text.append(text)
                #         except Exception as e:
                #             logger.warning(f"Failed to read {doc_path}: {e}")
        else:
            # Fall back to reading main 8-K file only (not exhibits)
            for doc_file in filing_dir.glob("*.htm"):
                name_lower = doc_file.name.lower()
                # Skip exhibits and other non-8K files
                if name_lower.startswith(("ex", "r1", "financial", "metalinks")):
                    continue
                try:
                    content = doc_file.read_text(encoding="utf-8", errors="ignore")
                    text = self._extract_text_content(content)
                    if text:
                        all_text.append(text)
                        break  # Only take the first main document
                except Exception:
                    pass

        return "\n\n".join(all_text)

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

    def _build_document_url(self, cik: str, accession_number: str, filename: str) -> str:
        """Build SEC EDGAR document URL."""
        if not accession_number:
            return ""

        # CIK without leading zeros for URL
        cik_stripped = cik.lstrip("0") or "0"
        # Remove dashes from accession number for URL path
        acc_no_dashes = accession_number.replace("-", "")
        return f"{self.SEC_BASE_URL}/{cik_stripped}/{acc_no_dashes}/{filename}"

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
