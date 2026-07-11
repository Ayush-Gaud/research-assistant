"""
memory/routing.py

Day 17 — memory-aware behavior in the planner's routing decision.

This is the piece that actually changes agent *behavior*: given a query and
the current MemorySnapshot, decide whether to hit search_arxiv/paper_fetch,
or skip straight to synthesis using cached knowledge.

This is intentionally a thin, testable layer that sits in front of your
existing planner routing (Day 9's planner node). Call `decide_next_action`
first; if it returns "use_cached_paper", short-circuit your normal
search_arxiv -> paper_fetch tool chain and go straight to the synthesizer
with the cached PaperRecord. Otherwise, fall through to your existing
LLM-based planner decision as before.

"""

import re
from typing import Optional

from memory.schema import MemorySnapshot

# Matches standard arXiv ID formats: 2106.09685, 2106.09685v2, arXiv:2106.09685
ARXIV_ID_PATTERN = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")


def extract_arxiv_id(query: str) -> Optional[str]:
    """
    Best-effort extraction of an explicit arxiv ID from a user query.
    Returns None if the query doesn't mention one directly (e.g. topic-only
    queries like "find papers on LoRA" — those still go through normal search).
    """
    match = ARXIV_ID_PATTERN.search(query)
    return match.group(1) if match else None


def decide_next_action(query: str, snapshot: MemorySnapshot) -> dict:
    """
    Returns a dict:
        {
            "action": "use_cached_paper" | "fall_through",
            "arxiv_id": str | None,
            "notice": str | None,   # human-readable, safe to show/prepend to the final answer
        }

    "fall_through" means: no memory shortcut applies, let the normal
    Day 9 planner (search_arxiv / retrieve_local / answer_now) decide.
    """
    arxiv_id = extract_arxiv_id(query)

    if arxiv_id and arxiv_id in snapshot.known_paper_ids:
        return {
            "action": "use_cached_paper",
            "arxiv_id": arxiv_id,
            "notice": (
                f"I've already read paper {arxiv_id} in a previous session — "
                f"using what I remember instead of re-fetching it."
            ),
        }

    return {"action": "fall_through", "arxiv_id": arxiv_id, "notice": None}


def topic_already_covered_notice(topic: str, snapshot: MemorySnapshot) -> Optional[str]:
    """
    Softer, topic-level version — doesn't skip a tool call (topics are broader
    than a single paper and probably still worth a fresh search), but gives the
    planner/synthesizer a notice it can surface to the user, e.g.
    "You explored this topic before; here's what's new since then."
    Purely informational — caller decides whether/how to use it.
    """
    normalized = topic.strip().lower()
    for past_topic in snapshot.recent_topics:
        if past_topic.strip().lower() == normalized:
            return f"You explored '{past_topic}' in a previous session."
    return None