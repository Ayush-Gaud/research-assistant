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

### Objectives
- Build the document ingestion pipeline for the RAG system.
- Generate embeddings and store paper chunks in a persistent vector database.
- Verify semantic retrieval from the local knowledge base.

### Completed
- Implemented a persistent ChromaDB vector store.
- Built a token-aware chunking pipeline using `tiktoken`.
- Added local embedding generation using `BAAI/bge-small-en-v1.5`.
- Implemented the complete ingestion pipeline to load, chunk, embed, and store papers.
- Created a corpus-fetching script to download and cache research papers.
- Successfully ingested papers and verified semantic retrieval with metadata persistence.

### Learned
- How vector databases store and index document embeddings.
- Importance of token-aware chunking for effective retrieval.
- How embeddings enable semantic search over research papers.
- How to build an end-to-end ingestion pipeline for a RAG application.

---

## Day 5 – Retrieval & Answer Generation

### Objectives
- Implement semantic retrieval from the local ChromaDB vector store.
- Build an end-to-end Retrieval-Augmented Generation (RAG) pipeline.
- Generate grounded answers using an LLM with proper source citations.

### Completed
- Implemented `rag/retrieve.py` to retrieve the most relevant paper chunks using semantic search.
- Implemented `rag/answer.py` to:
  - Retrieve relevant chunks.
  - Construct a context-aware prompt.
  - Generate answers using the Groq API.
  - Return answers with cited sources.
- Successfully tested the complete RAG pipeline on research-related queries.
- Verified that the assistant responds with grounded answers based only on retrieved paper excerpts.

### Learned
- How semantic retrieval works using vector embeddings.
- Importance of using the same embedding model for ingestion and retrieval.
- How Retrieval-Augmented Generation (RAG) combines retrieval with LLM reasoning.
- Prompt engineering techniques to reduce hallucinations and enforce grounded responses.
- Integrating external LLM APIs (Groq) into a Python application.

---

## Day 6 – End-to-End Testing & Evaluation

### Objectives
- Evaluate the complete RAG pipeline using a diverse set of test questions.
- Measure retrieval quality and answer correctness.
- Create a reusable evaluation log for future improvements.

### Completed
- Built an end-to-end test harness for the RAG pipeline.
- Tested the system with in-domain, reasoning, and out-of-domain queries.
- Logged answers, retrieved chunks, and source citations to a JSON file.
- Added support for manual verdicts and notes for qualitative evaluation.

### Learned
- How to systematically evaluate a RAG system beyond individual components.
- Importance of distinguishing retrieval failures from LLM reasoning failures.
- How structured evaluation logs help track progress as the system evolves.
- Identified key areas for future improvements, including retrieval quality and reranking.