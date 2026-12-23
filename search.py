"""Day 2: find evidence for each claim using Tavily."""

import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

from extract_claims import SAMPLE, extract_claims

load_dotenv()

CACHE_FILE = Path("cache.json")  # saved results, so repeats cost no credits


def reliability(url: str) -> float:
    """Rough score from the website's address. A simple guess, not proof."""
    host = urlparse(url).hostname or ""
    if host.endswith((".gov", ".edu", ".gov.in", ".ac.in")):
        return 0.9
    if host.endswith(("wikipedia.org", "britannica.com", "nature.com", "arxiv.org")):
        return 0.8
    if host.endswith(("reddit.com", "quora.com", "facebook.com", "x.com")):
        return 0.2
    return 0.5


def search(query: str, max_results: int = 5) -> list[dict]:
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    if query in cache:
        return cache[query]

    key = os.getenv("TAVILY_API_KEY")
    if not key:
        sys.exit("TAVILY_API_KEY is missing. Add it to your .env file.")

    for attempt in range(3):
        response = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {key}"},
            json={"query": query, "max_results": max_results, "search_depth": "basic"},
            timeout=30,
        )
        if response.status_code != 429:  # 429 means too many requests
            break
        time.sleep(5 * (attempt + 1))
    response.raise_for_status()

    evidence = [
        {
            "title": r["title"],
            "url": r["url"],
            "snippet": r["content"][:600],
            "reliability": reliability(r["url"]),
        }
        for r in response.json()["results"]
    ]
    evidence.sort(key=lambda e: e["reliability"], reverse=True)

    cache[query] = evidence
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return evidence


if __name__ == "__main__":
    results = [
        {"claim": c.text, "evidence": search(c.text)} for c in extract_claims(SAMPLE)
    ]
    print(json.dumps(results, indent=2))
