# SEC 8-K Hybrid Search

A hybrid search system for SEC 8-K filings using Qdrant's dual-vector approach (dense + sparse) with FastEmbed, ingesting data via Datamule, and exposing a FastAPI REST API.

## Features

- **Hybrid Search**: Combines semantic (dense) and keyword (sparse) vectors using RRF fusion
- **Recency Boosting**: Prioritizes recent filings (last 12 months) with configurable weights
- **Semantic Chunking**: Splits documents at natural breakpoints for better retrieval
- **Filtering**: Filter by company, date range, and 8-K item types
- **Grouped Results**: View results organized by company for competitive analysis

## Tech Stack

| Component | Technology |
|-----------|------------|
| Vector DB | Qdrant Cloud |
| Dense Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Sparse Embeddings | prithivida/Splade_PP_en_v1 |
| Data Ingestion | Datamule |
| API Framework | FastAPI |

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd sec-8k-search

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -e .
```

## Configuration

Copy the example environment file and update with your credentials:

```bash
cp .env.example .env
```

Edit `.env` with your Qdrant Cloud credentials:

```env
QDRANT_URL=https://your-cluster.cloud.qdrant.io:6333
QDRANT_API_KEY=your-api-key-here
```

## Usage

### 1. Setup Collection

Initialize the Qdrant collection:

```bash
python scripts/setup_collection.py create
```

### 2. Ingest Filings

Ingest 8-K filings for all configured companies:

```bash
python scripts/ingest.py ingest
```

Or ingest specific companies:

```bash
python scripts/ingest.py ingest -t AAPL -t MSFT -t GOOGL
```

With date range:

```bash
python scripts/ingest.py ingest -t AAPL --start 2023-01-01 --end 2025-01-01
```

### 3. Start API Server

```bash
uvicorn src.api.main:app --reload
```

API will be available at `http://localhost:8000`

- Interactive docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

### Search

```http
POST /api/v1/search
Content-Type: application/json

{
  "query": "leadership changes CEO",
  "ticker": "AAPL",
  "date_from": "2023-01-01",
  "date_to": "2025-01-01",
  "item_types": ["5.02"],
  "limit": 10,
  "recency_weight": 0.5
}
```

### Grouped Search

```http
POST /api/v1/search/grouped
Content-Type: application/json

{
  "query": "material agreements",
  "limit": 30
}
```

Returns results grouped by company.

### List Companies

```http
GET /api/v1/companies
```

### Health Check

```http
GET /api/v1/health
```

## 8-K Item Types

| Item | Description |
|------|-------------|
| 1.01 | Entry into Material Definitive Agreement |
| 2.02 | Results of Operations and Financial Condition |
| 5.02 | Departure/Election of Directors/Officers |
| 7.01 | Regulation FD Disclosure |
| 8.01 | Other Events |

[Full list in src/models/document.py](src/models/document.py)

## Target Companies

The system is configured to ingest ~40 companies including:

- **FAANG**: AAPL, AMZN, META, NFLX, GOOGL
- **Tech**: MSFT, NVDA, AMD, SNOW, BB
- **Medical Devices**: SIBN, MDT, SYK
- **Consumer**: RL, PVH, TPR
- **Food**: IVFH, USFD, SYY

See [src/config/settings.py](src/config/settings.py) for full list.

## How It Works

### Hybrid Search

1. **Query Embedding**: Generate both dense (semantic) and sparse (keyword) vectors
2. **Prefetch**: Search both vector spaces independently
3. **RRF Fusion**: Combine results using Reciprocal Rank Fusion
4. **Recency Rescoring**: Apply exponential decay to boost recent documents

### Recency Formula

```
final_score = (relevance_weight * rrf_score) + (recency_weight * exp_decay(filing_date))
```

- Scale: 365 days (documents 12 months old = 50% decay)
- Default weights: 0.5 relevance, 0.5 recency

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check .
```

## License

MIT
