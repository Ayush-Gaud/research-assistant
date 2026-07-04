# Development Log

---

## Day 1 – Project Setup & FastAPI

### Objectives
- Set up the project structure.
- Create and activate a Python virtual environment.
- Install FastAPI and Uvicorn.
- Build the first API endpoint.

### Completed
- Created project directory structure.
- Created a dedicated Python virtual environment.
- Installed project dependencies.
- Implemented a basic FastAPI application.
- Added a `GET /` endpoint returning a "Hello World" response.
- Verified the API using Swagger UI (`/docs`).

### Learned
- Basics of FastAPI.
- Running a FastAPI application with Uvicorn.
- Python virtual environments.
- API endpoint creation.

---

## Day 2 – arXiv Search Tool

### Objectives
- Build a reusable tool for searching research papers from arXiv.

### Completed
- Implemented `tools/arxiv_search.py`.
- Connected to the official arXiv API.
- Parsed XML responses using `feedparser`.
- Created a structured `ArxivPaper` dataclass.
- Returned paper metadata including:
  - arXiv ID
  - Title
  - Abstract
  - Authors
  - Published date
  - Updated date
  - Paper URL
  - PDF URL
- Added type hints and documentation.
- Added a standalone test using `__main__`.

### Learned
- Working with REST APIs.
- Parsing XML feeds.
- Using dataclasses.
- Designing reusable Python modules.

---

## Day 3 – Paper Fetch & Local Storage

### Objectives
- Fetch complete information for a paper.
- Store fetched papers locally for future RAG ingestion.

### Completed
- Implemented `tools/paper_fetch.py`.
- Fetch paper metadata from arXiv using paper ID.
- Download paper PDFs.
- Extract text using `PyPDF`.
- Created `FetchedPaper` dataclass.
- Added caching to avoid repeated downloads.
- Saved papers locally as JSON inside `data/raw/`.
- Added helper functions:
  - `fetch_paper_metadata()`
  - `fetch_pdf_full_text()`
  - `fetch_paper()`
  - `save_paper()`
  - `load_paper()`
  - `fetch_and_save()`
- Added error handling for failed PDF extraction.

### Learned
- Downloading and processing PDFs.
- Extracting text using `PyPDF`.
- Designing a local data cache.
- Separating metadata retrieval from storage logic.

---

## Day 4 – RAG Ingestion Pipeline

### Completed
- Implemented a persistent **ChromaDB** vector store (`rag/store.py`).
- Built a **token-aware chunking** pipeline using `tiktoken` (500-token chunks with 50-token overlap).
- Added **local embedding generation** using `BAAI/bge-small-en-v1.5`.
- Implemented the complete ingestion pipeline (`rag/ingest.py`) to:
  - Load cached papers
  - Chunk text
  - Generate embeddings
  - Store chunks with metadata in ChromaDB
- Created `scripts/fetch_corpus.py` to fetch and cache research papers for ingestion.

### Verification
- Successfully ingested papers into ChromaDB.
- Verified chunk storage and metadata persistence.
- Performed semantic search and confirmed retrieval of relevant paper chunks for natural language queries.

### Next
- Build the retrieval module (`rag/retrieval.py`) to expose semantic search as a reusable interface.