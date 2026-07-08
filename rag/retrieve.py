"""
Retrieval: embed a query and pull top-k relevant chunks from the vector store.
Uses the SAME embed_texts as ingestion — critical, or vectors won't compare correctly.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

from rag.embeddings import embed_texts
from rag.store import VectorStore


@dataclass
class RetrievedChunk:
    text: str
    arxiv_id: str
    title: str
    authors: str
    published: str 
    updated: str
    url: str
    chunk_index: int
    source: str          # "abstract" or "full_text"
    distance: float       # lower = more similar (cosine distance)

    @property
    def score(self) -> float:
        return 1 - self.distance

def retrieve(
    query: str,
    store: Optional[VectorStore] = None,
    top_k: int = 5,
    where: Optional[Dict] = None,
) -> List[RetrievedChunk]:
    """
    Retrieve the top_k most relevant chunks for a query.

    Args:
        query: natural language question
        store: VectorStore instance (creates a new one if not provided)
        top_k: number of chunks to return
        where: optional metadata filter, e.g. {"arxiv_id": "2106.09685"}

    Returns:
        List of RetrievedChunk, ordered by relevance (most relevant first).
    """
    store = store or VectorStore()

    query_embedding = embed_texts([query])[0]
    raw = store.query(query_embedding=query_embedding, top_k=top_k, where=where)

    chunks = []
    # Chroma returns parallel lists nested one level for the single query
    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        chunks.append(
            RetrievedChunk(
                text=doc,
                arxiv_id=meta["arxiv_id"],
                title=meta["title"],
                authors=meta['authors'],
                published=meta['published'],
                updated=meta['updated'],
                url=meta["url"],
                chunk_index=meta["chunk_index"],
                source=meta["source"],
                distance=dist,
            )
        )

    return chunks



if __name__ == "__main__":
    # Manual smoke test — run: python rag/retrieve.py
    query = "How does LoRA reduce the number of trainable parameters?"
    results = retrieve(query, top_k=5)

    print(f"Query: {query}\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r.title} (dist={r.distance:.4f}, source={r.source})")
        print(f"    {r.text[:500]}...\n")