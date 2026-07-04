# scripts/run_full_pipeline.py
"""
End-to-end Week 1 pipeline runner.
Runs search -> fetch -> ingest -> test, printing checkpoints along the way.
Use this any time you want to validate the whole week's work still works.
"""

import sys
import time

def checkpoint(name):
    print(f"\n{'='*80}\n>>> {name}\n{'='*80}")

def main():
    checkpoint("Step 1: arXiv search (Day 2)")
    from tools.arxiv_search import search_arxiv
    results = search_arxiv("LoRA fine-tuning", max_results=5)
    assert len(results) > 0, "Search returned no results — check network/API"
    print(f"OK — {len(results)} papers found.")

    checkpoint("Step 2: Fetch + cache corpus (Day 3)")
    from tools.paper_fetch import fetch_and_save
    TOPIC = "LoRA fine-tuning"
    corpus = search_arxiv(TOPIC, max_results=10)
    for paper in corpus:
        fetch_and_save(paper.arxiv_id, include_full_text=True)
        time.sleep(3)
    print(f"OK — {len(corpus)} papers fetched/cached.")

    checkpoint("Step 3: Ingest (Day 4)")
    from rag.ingest import ingest_all_raw_papers
    from rag.store import VectorStore
    ingest_all_raw_papers()
    count = VectorStore().count()
    assert count > 0, "Vector store is empty after ingestion — something failed"
    print(f"OK — {count} chunks in store.")

    checkpoint("Step 4: Retrieve + Answer smoke test (Day 5)")
    from rag.answer import answer_question
    result = answer_question("How does LoRA reduce the number of trainable parameters?")
    assert result.answer and result.sources, "Answer or sources came back empty"
    print(f"OK — answer generated with {len(result.sources)} sources.")

    checkpoint("Step 5: Full test harness (Day 6)")
    from scripts.test_pipeline import run_all_tests, save_log
    test_results = run_all_tests()
    save_log(test_results)
    print(f"OK — {len(test_results)} test questions logged.")

    checkpoint("ALL CHECKS PASSED — Week 1 pipeline is healthy")

if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n\n❌ PIPELINE CHECK FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ UNEXPECTED ERROR: {e}")
        raise

if __name__ == "__main__":
    main()