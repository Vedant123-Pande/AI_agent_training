"""Day 5: score the agent on the test set.

python evaluate.py               agent on the dev answers
python evaluate.py --baseline    plain Gemini with no search, for comparison
python evaluate.py --held_out    final check only
"""

import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from extract_claims import MODEL
from verify import Judgement, verify

load_dotenv()

BAD = {"factual_error", "fabricated_citation", "contradiction", "unsupported"}
SKIP = {"a", "an", "the", "is", "was", "in", "of", "and", "it", "its", "her", "his"}


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - SKIP


def match(expected: list[dict], predicted: list[dict]) -> dict[int, dict]:
    """Pair each expected claim with the extracted claim that shares most words."""
    pairs = []
    for i, e in enumerate(expected):
        for j, p in enumerate(predicted):
            a, b = words(e["text"]), words(p["claim"])
            pairs.append((len(a & b) / max(len(a | b), 1), i, j))
    found, used = {}, set()
    for score, i, j in sorted(pairs, reverse=True):
        if score >= 0.35 and i not in found and j not in used:
            found[i] = predicted[j]
            used.add(j)
    return found


def baseline(answer: str) -> list[dict]:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    schema = list[Judgement]
    response = client.models.generate_content(
        model=MODEL,
        contents=(
            "Split this text into atomic factual claims and fact-check each from "
            "your own knowledge. Put the claim itself in 'explanation'. "
            "Use source_number 0 and leave the math fields empty.\n\n" + answer
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema
        ),
    )
    return [{"claim": j["explanation"], "label": j["label"]} for j in json.loads(response.text)]


def with_retry(function, answer):
    for attempt in range(3):
        try:
            return function(answer)
        except Exception as error:
            if attempt == 2:
                raise
            print(f"  error, waiting then retrying: {error}")
            time.sleep(60)


def ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def main():
    split = "held_out" if "--held_out" in sys.argv else "dev"
    run = baseline if "--baseline" in sys.argv else verify
    with open("test_set.json", encoding="utf-8") as f:
        data = [d for d in json.load(f) if d["split"] == split]

    tp = fp = fn = right = total = missed = 0
    start = time.time()
    for item in data:
        predicted = with_retry(run, item["answer"])
        found = match(item["claims"], predicted)
        for i, expected in enumerate(item["claims"]):
            got = found[i]["label"] if i in found else "not extracted"
            truth, flagged = expected["label"] in BAD, got in BAD
            total += 1
            missed += i not in found
            right += got == expected["label"]
            tp += truth and flagged
            fp += flagged and not truth
            fn += truth and not flagged
            if got != expected["label"]:
                print(f"  wrong: {expected['text']} | expected {expected['label']}, got {got}")

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    print(f"\n{'baseline' if run is baseline else 'agent'} on {split}: {total} claims")
    print(f"Precision       {precision:.2f}")
    print(f"Recall          {recall:.2f}")
    print(f"F1              {ratio(2 * precision * recall, precision + recall):.2f}")
    print(f"False positives {fp}")
    print(f"Label accuracy  {ratio(right, total):.2f}")
    print(f"Not extracted   {missed}")
    print(f"Seconds/answer  {ratio(time.time() - start, len(data)):.1f}")


if __name__ == "__main__":
    main()
