# Hallucination Detection Agent

Checks an AI-generated answer claim by claim, cites sources and rewrites the answer.

**Problem statement:** PS01, Hallucination Detection and Fact Verification (LearningPanda National AI Agent Hackathon).

## How it works

```mermaid
flowchart LR
    A[AI answer] --> B[Extract claims<br>Gemini]
    B --> C[Search evidence<br>Tavily]
    C --> D[Judge claims<br>Gemini]
    D --> E[Check arithmetic<br>Python]
    E --> F[Rewrite answer<br>Gemini]
    F --> G[Corrected answer, sources, log]
```

It is a single agent with a fixed sequence of steps.

Labels: supported, factual error, fabricated citation, contradiction, unsupported, unverifiable.
Claims with confidence below 0.6 are flagged for human review.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key
TAVILY_API_KEY=your_key
```

## Run

```
streamlit run app.py            # web page
python correct.py my.txt        # command line
python evaluate.py              # score on the test set
python evaluate.py --baseline   # plain Gemini, no search
```

## Results

Model: `gemini-3.5-flash-lite`. Positive class: factual error, fabricated citation, contradiction, unsupported.

| Set | System | Precision | Recall | F1 | Exact label accuracy |
|---|---|---|---|---|---|
| Dev (21 claims) | Agent | 1.00 | 1.00 | 1.00 | 0.90 |
| Dev (21 claims) | Plain Gemini | 1.00 | 0.91 | 0.95 | 0.95 |
| Held-out (6 claims) | Agent | 1.00 | 1.00 | 1.00 | 1.00 |
| Held-out (6 claims) | Plain Gemini | 1.00 | 1.00 | 1.00 | 0.83 |

How to read these:
- The test set is small and hand-written, so these are not general accuracy figures.
- Prompts and code were adjusted using the dev set.
- Results vary between runs. An earlier dev run scored the agent's F1 at 0.95.
- The plain model's one dev miss was a claim the scorer could not match, not necessarily a wrong verdict.
- This test does not show that the agent detects false claims better than the plain model. What it adds is source links, confidence scores, review flags and a corrected answer.
- Speed is not reported in the table because free-tier retries distorted the timings.

## Limitations

- Source reliability is guessed from the web address only.
- Search uses the claim's own wording and can miss correcting evidence.
- Fabricated citations are judged from web search; there is no Crossref or arXiv lookup yet.
- Private claims can be wrongly marked supported (seen with "my neighbour's cat slept 14 hours").
- Confidence is the model's own estimate and has not been calibrated.
- Free API limits and busy servers can slow or stop a run.

## Future work

Crossref and arXiv lookup, better search queries, a larger test set, calibrated confidence.

## AI assistance

Built with help from Claude (AI assistant) for code and documentation.
