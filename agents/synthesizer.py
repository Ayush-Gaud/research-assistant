"""
Synthesizer node: takes whatever's in state["retrieved_docs"] and produces
a final cited answer. Adapted from rag/answer.py, but reads from graph state
instead of calling retrieve() itself.
"""

# import json
import requests
from collections import OrderedDict
from typing import List, Dict

OLLAMA_URL = "http://localhost:11434/api/chat"
SYNTH_MODEL = "llama3.1:8b"

SYSTEM_PROMPT = """You are a research assistant answering questions using only the provided paper excerpts.

Rules:
- Only use information from the provided excerpts. Do not use outside knowledge.
- If the excerpts don't contain enough information to answer, say so explicitly.
- Cite sources inline using [n] notation matching the excerpt numbers given.
- Excerpts come from DIFFERENT papers. Never merge findings from different papers into
  a single claim unless the question explicitly asks for a comparison.
- If different papers make conflicting or differing claims, point out the disagreement
  explicitly rather than silently picking one.
- Your answer must be written entirely in your own words. Do not include any raw text,
  equations, or notation copied directly from the excerpts — describe formulas and results
  in plain language instead of reproducing their symbols.
- Do not begin your answer with equations, symbols, or excerpt fragments. Start directly
  with a plain-language sentence answering the question.
- Be concise and precise. Do not pad the answer with filler.
"""


def sanitize_answer(text: str) -> str:
    lines = text.split("\n")
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        alpha_chars = sum(c.isalpha() for c in stripped)
        # skip only lines that look like formula/junk fragments, not short prose
        looks_like_junk = alpha_chars / len(stripped) < 0.3 or stripped.startswith(("$", "\\", "```"))
        if not looks_like_junk:
            return "\n".join(lines[i:]).strip()
    return text.strip()


def group_chunks_by_paper(chunks: List[Dict]) -> "OrderedDict[str, List[Dict]]":
    grouped = OrderedDict()
    for chunk in chunks:
        grouped.setdefault(chunk["arxiv_id"], []).append(chunk)
    return grouped


def build_context_block(grouped: "OrderedDict[str, List[Dict]]") -> str:
    lines = []
    for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1):
        title = paper_chunks[0]["title"]
        excerpt_text = "\n---\n".join(c["text"] for c in paper_chunks)
        lines.append(f"[{i}] Source: {title} ({arxiv_id})\n{excerpt_text}\n")
    return "\n".join(lines)


def synthesizer_node(state: dict) -> dict:
    query = state["query"]
    chunks = state.get("retrieved_docs", [])

    if not chunks:
        notice = state.get("memory_notice")
        answer = "I couldn't find any relevant information for this question, either locally or via search."
        if notice:
            answer = f"{notice}\n\n{answer}"
        return {
            "answer": answer,
            "sources": [],
            "tool_calls": state.get("tool_calls", []) + ["synthesizer(no_docs)"],
        }

    grouped = group_chunks_by_paper(chunks)
    context_block = build_context_block(grouped)

    user_prompt = f"""Question: {query}

Excerpts:
{context_block}

Answer the question using only the excerpts above. Cite using [n]."""

    try:
        response = requests.post(OLLAMA_URL, json={
            "model": SYNTH_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0},
            "stream": False,
        }, timeout=240)
        response.raise_for_status()
        raw = response.json()["message"]["content"]
        answer_text = sanitize_answer(raw)
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError, KeyError) as e:
        answer_text = f"[ERROR: could not reach local Ollama server — {e}]"

    if state.get("memory_notice"):
        answer_text = f"{state['memory_notice']}\n\n{answer_text}" if answer_text else state["memory_notice"]

    sources = [
        {"n": i, "title": paper_chunks[0].get("title", ""), "url": paper_chunks[0].get("url", ""), "arxiv_id": arxiv_id}
        for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1)
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "tool_calls": state.get("tool_calls", []) + [f"synthesizer({len(grouped)} papers)"],
    }