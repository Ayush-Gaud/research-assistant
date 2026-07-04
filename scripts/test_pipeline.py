"""
Day 6: End-to-end manual test harness.
Runs a set of real questions through the full RAG pipeline (retrieve + answer),
prints results for manual review, and logs everything to a JSON file so
failures can be reused for Week 4's eval set.
"""

import json
import os
from datetime import datetime, timezone
# from dataclasses import asdict

from rag.answer import answer_question
from rag.retrieve import retrieve

LOG_DIR = "eval"
LOG_FILE = os.path.join(LOG_DIR, "day6_test_log.json")

# --- Your test questions ---
# Mix of: answerable from corpus, partially answerable, and clearly out-of-corpus.
# Edit TOPIC-specific questions to match whatever you ingested in Day 4.
TEST_QUESTIONS = [
    "How does LoRA reduce the number of trainable parameters?",
    "What rank values did the LoRA paper experiment with?",
    "What are the main limitations of LoRA fine-tuning?",
    "How does LoRA compare to full fine-tuning in terms of performance?",
    "What is federated LoRA and why is aggregation a challenge?",
    "What learning rate strategies work best for LoRA fine-tuning?",
    "Summarize the key contribution of the LoRA-FAIR paper.",
    "What is the capital of India?",  # deliberate out-of-corpus control
    "How do I train a diffusion model from scratch?",  # plausible-sounding but likely out-of-corpus
    "What datasets were used to evaluate LoRA in the original paper?",
]


def run_single_test(query: str) -> dict:
    """Run one query through retrieval + answer, capture everything needed for review."""
    retrieved = retrieve(query, top_k=5)
    result = answer_question(query, top_k=5)

    return {
        "query": query,
        "answer": result.answer,
        "sources": result.sources,
        "retrieved_chunks_preview": [
            {
                "title": r.title,
                "arxiv_id": r.arxiv_id,
                "distance": round(r.distance, 4),
                "text_preview": r.text[:200],
            }
            for r in retrieved
        ],
        # You fill these in manually after reading the output:
        "manual_verdict": None,     # "pass" | "fail" | "partial"
        "manual_notes": "",
    }


def run_all_tests(questions=TEST_QUESTIONS) -> list:
    results = []
    for i, q in enumerate(questions, 1):
        print(f"\n{'='*80}\n[{i}/{len(questions)}] {q}\n{'='*80}")
        result = run_single_test(q)

        print(f"\nAnswer:\n{result['answer']}\n")
        print("Retrieved chunks:")
        for j, chunk in enumerate(result["retrieved_chunks_preview"], 1):
            print(f"  ({j}) {chunk['title']} [dist={chunk['distance']}]")
            print(f"      {chunk['text_preview']}...")

        results.append(result)

    return results


def save_log(results: list, path: str = LOG_FILE):
    os.makedirs(LOG_DIR, exist_ok=True)
    payload = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "num_questions": len(results),
        "results": results,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n\nLogged {len(results)} test results to {path}")


if __name__ == "__main__":
    results = run_all_tests()
    save_log(results)