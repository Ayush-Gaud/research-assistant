import json
import requests

from memory.context_injection import format_memory_context
from memory.routing import decide_next_action

OLLAMA_URL = "http://localhost:11434/api/chat"
PLANNER_MODEL = "llama3.1:8b"

PLANNER_SYSTEM_PROMPT = """You are a routing planner for a research assistant agent.
Given the user's query and what has already been retrieved, decide the single next action.

Return ONLY a JSON object, no other text, in this exact shape:
{"action": "search_arxiv" | "retrieve_local" | "answer_now" | "compare_papers", "reason": "<one short sentence>"}

Rules:
- Use "search_arxiv" if the query needs papers we don't have yet (new topic, no local docs retrieved).
- Use "retrieve_local" if we likely already have relevant papers ingested locally and haven't checked yet.
- Use "compare_papers" ONLY if the query explicitly asks to compare, contrast, or evaluate differences
  between multiple papers/approaches, AND retrieved_docs already contains 2 or more distinct papers.
- Use "answer_now" if we already have enough retrieved_docs or search_results to answer, or the query needs no external info.
- If search_results is already populated (has_search_results: true), do NOT choose "search_arxiv" again — choose "answer_now" or "retrieve_local" instead.
- If retrieved_docs is already populated (has_retrieved_docs: true), do NOT choose "retrieve_local" again.
"""

VALID_ACTIONS = {"search_arxiv", "retrieve_local", "answer_now", "compare_papers"}

# Keywords that signal the user actually wants a comparison. The planner model
# reliably picks up on numeric/boolean context fields (distinct_papers_retrieved)
# but unreliably enforces prose-only conditions ("query explicitly asks to
# compare") — so we gate this in code rather than trusting the prompt alone.
COMPARE_KEYWORDS = {
    "compare", "comparison", "versus", " vs ", " vs. ",
    "contrast", "difference", "differ", "which is better",
}


def query_requests_comparison(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in COMPARE_KEYWORDS)


def _get_memory_context(state: dict) -> str | None:
    if state.get("memory_context"):
        return state["memory_context"]

    memory_store = state.get("memory_store")
    if memory_store is None:
        return None

    snapshot = memory_store.get_memory_snapshot()
    return format_memory_context(snapshot)


def planner_node(state: dict) -> dict:
    hop_count = state.get("hop_count", 0)
    if hop_count >= 4:  # safety valve
        return {
            "next_action": "answer_now",
            "hop_count": hop_count + 1,
            "tool_calls": state.get("tool_calls", []) + ["planner:forced_answer_now(max_hops)"],
        }

    retrieved_docs = state.get("retrieved_docs", [])
    query = state["query"]
    memory_store = state.get("memory_store")
    memory_context = _get_memory_context(state)

    if memory_store is not None and hop_count == 0:  # only check memory on the first hop
        snapshot = memory_store.get_memory_snapshot()
        routing_decision = decide_next_action(query, snapshot)
        if routing_decision["action"] == "use_cached_paper":
            cached = memory_store.get_paper(routing_decision["arxiv_id"])
            if cached is not None:
                return {
                    "next_action": "retrieve_local",
                    "hop_count": hop_count + 1,
                    "tool_calls": state.get("tool_calls", []) + [f"planner:use_cached_paper({cached.arxiv_id})"],
                    "memory_notice": routing_decision["notice"],
                    "retrieval_filter": {"arxiv_id": cached.arxiv_id},
                    "retrieved_docs": [{
                        "arxiv_id": cached.arxiv_id,
                        "title": cached.title,
                        "url": cached.url or "",
                        "text": cached.abstract or f"Cached paper {cached.arxiv_id}",
                        "source": "memory",
                        "chunk_index": 0,
                        "distance": 0.0,
                    }],
                }

    try:
        distinct_papers = len(
            set(d.get("arxiv_id") for d in retrieved_docs if d.get("arxiv_id"))
        ) if retrieved_docs else 0

        user_context = {
            "query": query,
            "has_retrieved_docs": bool(retrieved_docs),
            "distinct_papers_retrieved": distinct_papers,
            "has_search_results": bool(state.get("search_results")),
        }

        system_prompt = PLANNER_SYSTEM_PROMPT
        if memory_context:
            system_prompt = f"{system_prompt}\n\n{memory_context}"

        response = requests.post(OLLAMA_URL, json={
            "model": PLANNER_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_context)},
            ],
            "format": "json",
            "options": {"temperature": 0},
            "stream": False,
        }, timeout=60)
        response.raise_for_status()
        raw = response.json()["message"]["content"]
        parsed = json.loads(raw)
        action = parsed.get("action")
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action from planner: {action}")

        # --- Code-level overrides: don't trust the small model to self-police
        # rules that are only stated in prose. These enforce the prompt's own
        # rules deterministically instead of hoping they're followed. ---

        # Rule: compare_papers requires the query to actually ask for a comparison,
        # not just "2+ distinct papers happen to be in state" (which the model
        # over-weights since it's a concrete field it can see).
        if action == "compare_papers" and not query_requests_comparison(query):
            action = "answer_now"

        # Rule: don't re-search if we already have search_results.
        if action == "search_arxiv" and state.get("search_results"):
            action = "answer_now"

        # Rule: don't re-retrieve locally if we already have retrieved_docs.
        if action == "retrieve_local" and retrieved_docs:
            action = "answer_now"

    except (requests.ConnectionError, requests.Timeout, requests.HTTPError,
            json.JSONDecodeError, ValueError, KeyError) as e:
        print(f"[planner] error: {e}")
        action = "answer_now"

    return {
        "next_action": action,
        "hop_count": hop_count + 1,
        "tool_calls": state.get("tool_calls", []) + [f"planner:{action}"],
        "memory_notice": state.get("memory_notice"),
    }