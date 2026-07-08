"""
Comparator node: given 2+ papers already in retrieved_docs, produce a
structured comparison (method, results, limitations) instead of a
single narrative answer.
"""

import json
import requests
from collections import OrderedDict
from typing import List, Dict

OLLAMA_URL = "http://localhost:11434/api/chat"
COMPARATOR_MODEL = "llama3.1:8b"

COMPARATOR_SYSTEM_PROMPT = """You are a research assistant comparing multiple papers.
You will be given excerpts from 2 or more papers. Produce a structured comparison.

Return ONLY a JSON object, no other text, in this exact shape:
{
  "papers": [
    {
      "n": 1,
      "method": "<1-2 sentence description of the paper's method/approach>",
      "results": "<1-2 sentence description of key results, if stated in excerpts>",
      "limitations": "<1-2 sentence description of limitations, if stated in excerpts>"
    }
  ],
  "key_differences": "<2-3 sentence summary of how the papers differ from each other>"
}

Rules:
- Only use information present in the excerpts. If results or limitations aren't stated, say "Not stated in excerpts" for that field.
- Write entirely in your own words — do not copy raw equations or notation from the excerpts.
- Do not invent findings not present in the excerpts.
"""


def group_chunks_by_paper(chunks: List[Dict]) -> "OrderedDict[str, List[Dict]]":
    grouped = OrderedDict()
    for chunk in chunks:
        grouped.setdefault(chunk["arxiv_id"], []).append(chunk)
    return grouped


def build_context_block(grouped: "OrderedDict[str, List[Dict]]", max_chunks_per_paper: int = 2) -> str:
    lines = []
    for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1):
        title = paper_chunks[0]["title"]
        limited_chunks = paper_chunks[:max_chunks_per_paper]
        excerpt_text = "\n---\n".join(c["text"] for c in limited_chunks)
        lines.append(f"[{i}] Source: {title} ({arxiv_id})\n{excerpt_text}\n")
    return "\n".join(lines)


MAX_PAPERS_TO_COMPARE = 3

def compare_papers_node(state: dict) -> dict:
    query = state["query"]
    chunks = state.get("retrieved_docs", [])
    grouped = group_chunks_by_paper(chunks)

    if len(grouped) < 2:
        return {
            "answer": "I need at least 2 distinct papers already retrieved to compare — "
                      "try asking me to search or retrieve relevant papers first.",
            "sources": [],
            "tool_calls": state.get("tool_calls", []) + ["comparator(insufficient_papers)"],
        }

    # Cap to top N most relevant distinct papers (grouped preserves retrieval-rank order)
    if len(grouped) > MAX_PAPERS_TO_COMPARE:
        grouped = OrderedDict(list(grouped.items())[:MAX_PAPERS_TO_COMPARE])

    context_block = build_context_block(grouped)
    user_prompt = f"""Question: {query}

Excerpts:
{context_block}

Compare these papers as instructed."""

    try:
        response = requests.post(OLLAMA_URL, json={
            "model": COMPARATOR_MODEL,
            "messages": [
                {"role": "system", "content": COMPARATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "options": {"temperature": 0},
            "stream": False,
        }, timeout=240)
        response.raise_for_status()
        raw = response.json()["message"]["content"]
        print(f"[compare_papers_node] raw response: {raw[:800]}")  # temporary debug — remove once working
        comparison = json.loads(raw)

        lines = []
        for p in comparison.get("papers", []):
            lines.append(f"[{p['n']}] Method: {p['method']}")
            lines.append(f"    Results: {p['results']}")
            lines.append(f"    Limitations: {p['limitations']}\n")
        lines.append(f"Key differences: {comparison.get('key_differences', 'Not stated.')}")
        answer_text = "\n".join(lines)

    except (requests.ConnectionError, requests.Timeout, requests.HTTPError,
            json.JSONDecodeError, KeyError) as e:
        print(f"[compare_papers_node] error: {e}")
        answer_text = f"[ERROR: comparison failed — {e}]"

    sources = [
        {"n": i, "title": paper_chunks[0]["title"], "url": paper_chunks[0]["url"], "arxiv_id": arxiv_id}
        for i, (arxiv_id, paper_chunks) in enumerate(grouped.items(), 1)
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "tool_calls": state.get("tool_calls", []) + [f"comparator({len(grouped)} papers)"],
    }