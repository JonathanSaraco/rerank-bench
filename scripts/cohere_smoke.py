"""One cheap call to confirm your API key and model name work, before the full run.

Usage:
    export COHERE_API_KEY=...        # or: uv run --env-file .env python scripts/cohere_smoke.py
    uv run python scripts/cohere_smoke.py
    uv run python scripts/cohere_smoke.py --model <model name from Cohere's docs>
"""
import argparse

from rerank_bench.cohere_rerank import CohereReranker

p = argparse.ArgumentParser()
p.add_argument("--model", default="rerank-v3.5")
args = p.parse_args()

r = CohereReranker(args.model, cache_dir=None)
out = r.rerank(
    "Does aspirin help the heart?",
    [
        ("a", "Sourdough bread recipes."),
        ("b", "Aspirin lowers the risk of heart attack in adults."),
        ("c", "Stock markets fell sharply today."),
    ],
)
print(out)
print(f"API latency: {r.api_seconds * 1000:.0f} ms")
assert out[0][0] == "b", "Expected the aspirin document first"
print("OK")
