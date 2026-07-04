import time
from tools.arxiv_search import search_arxiv
from tools.paper_fetch import fetch_and_save

TOPIC = "LoRA fine-tuning"  # <-- your chosen topic from Day 2/3

results = search_arxiv(TOPIC, max_results=10)
for paper in results:
    fetch_and_save(paper.arxiv_id, include_full_text=True)
    time.sleep(3)