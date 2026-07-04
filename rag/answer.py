from typing import List, Dict
from dataclasses import dataclass
from collections import OrderedDict

from rag.retrieve import retrieve, RetrievedChunk

from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
_client = Groq()
LLM_MODEL = "llama-3.1-8b-instant"  # llama-3.3-70b-versatile

def _call_llm_with_retry(messages, max_retries=2, base_wait=15):
    """
    Call Groq with basic retry on rate limits.
    On daily-limit errors (long wait times), retrying won't help within a test run —
    this mainly protects against short per-minute limit blips.
    """
    for attempt in range(max_retries + 1):
        try:
            return _client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0,
            )
        except RateLimitError as e:
            if attempt == max_retries:
                raise
            wait = base_wait * (attempt + 1)
            print(f"[rate limit] retrying in {wait}s... ({e})")
            time.sleep(wait)

SYSTEM_PROMPT = """You are a research assistant answering questions using only the provided paper excerpts.

Rules:
- Only use information from the provided excerpts. Do not use outside knowledge.
- If the excerpts don't contain enough information to answer, say so explicitly.
- Cite sources inline using [n] notation matching the excerpt numbers given.
- Excerpts come from DIFFERENT papers. Never merge findings from different papers into
  a single claim unless the question explicitly asks for a comparison. If a question refers
  to "the X paper" ambiguously and multiple distinct papers could match, say which paper you
  are answering about and note the ambiguity rather than blending results.
- NEVER copy or repeat excerpt text verbatim, including equations, tables, or formatting
  artifacts. Always paraphrase in your own words. Do not include raw excerpt content in
  your answer under any circumstance.
- Be concise and precise. Do not pad the answer with filler.
"""


@dataclass
class AnswerResult:
    answer: str
    sources: List[Dict]


def group_chunks_by_paper(chunks: List[RetrievedChunk]) -> "OrderedDict[str, List[RetrievedChunk]]":
    """
    Group retrieved chunks by arxiv_id, preserving the order in which each
    paper first appeared (i.e. by best relevance rank).
    """
    grouped = OrderedDict()
    for chunk in chunks:
        grouped.setdefault(chunk.arxiv_id, []).append(chunk)
    return grouped


def build_context_block(grouped: "OrderedDict[str, List[RetrievedChunk]]") -> str:
    """One numbered entry per PAPER, with its matched excerpt(s) concatenated underneath."""
    lines = []
    for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1):
        title = paper_chunks[0].title
        excerpt_text = "\n---\n".join(c.text for c in paper_chunks)
        lines.append(f"[{i}] Source: {title} ({arxiv_id})\n{excerpt_text}\n")
    return "\n".join(lines)


def answer_question(query: str, top_k: int = 5) -> AnswerResult:
    chunks = retrieve(query, top_k=top_k)

    if not chunks:
        return AnswerResult(
            answer="I couldn't find any relevant information in the local paper collection.",
            sources=[],
        )

    grouped = group_chunks_by_paper(chunks)
    context_block = build_context_block(grouped)

    user_prompt = f"""Question: {query}

Excerpts:
{context_block}

Answer the question using only the excerpts above. Cite using [n]."""

    try:
        response = _call_llm_with_retry([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
        answer_text = response.choices[0].message.content
    except RateLimitError as e:
        answer_text = f"[ERROR: rate limit hit, could not generate answer — {e}]"


    sources = [
        {"n": i, "title": paper_chunks[0].title, "url": paper_chunks[0].url, "arxiv_id": arxiv_id}
        for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1)
    ]

    return AnswerResult(answer=answer_text, sources=sources)


if __name__ == "__main__":
    query = "How does LoRA reduce the number of trainable parameters?"
    result = answer_question(query)

    print(f"Q: {query}\n")
    print(f"A: {result.answer}\n")
    print("Sources:")
    for s in result.sources:
        print(f"  [{s['n']}] {s['title']} — {s['url']}")