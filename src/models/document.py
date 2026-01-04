"""Domain models for SEC filings and chunks."""

from dataclasses import dataclass, field
from datetime import date


@dataclass
class Filing:
    """Represents a parsed SEC 8-K filing."""

    cik: str
    ticker: str
    company_name: str
    filing_date: date
    accession_number: str
    item_types: list[str]
    text_content: str
    document_url: str

    def __post_init__(self) -> None:
        """Validate and normalize fields."""
        self.ticker = self.ticker.upper()
        self.cik = self.cik.zfill(10)  # Pad CIK to 10 digits


@dataclass
class FilingChunk:
    """Represents a chunk of a filing for vector storage."""

    chunk_id: str
    text: str
    chunk_index: int
    total_chunks: int

    # Inherited from parent filing
    cik: str
    ticker: str
    company_name: str
    filing_date: str  # ISO format for Qdrant datetime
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


# 8-K Item types reference
ITEM_TYPES = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of Direct Financial Obligation",
    "2.04": "Triggering Events for Financial Obligations",
    "2.05": "Costs Associated with Exit Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": "Non-Reliance on Previous Financial Statements",
    "5.01": "Change in Control",
    "5.02": "Departure/Election of Directors/Officers",
    "5.03": "Amendments to Articles/Bylaws",
    "5.04": "Temporary Suspension of Trading",
    "5.05": "Amendment to Code of Ethics",
    "5.07": "Submission of Matters to Vote",
    "5.08": "Shareholder Director Nominations",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}
