"""Cohere Rerank backend with the same interface as rerank.Reranker.

Why the extras:
- Disk cache: every (model, query, candidate set) is called once, ever. Reruns are free and
  reproducible, and they don't burn trial-key quota.
- Throttle: trial keys have a low requests-per-minute limit, so real API calls are spaced out.
- Retry on HTTP 429 (rate limited) with a growing wait.
- Latency: the time spent inside real API calls is tracked in `api_seconds` (and stored in the
  cache, so cached reruns report the original latency). That is network + server time, so it is
  NOT comparable to local CPU inference time. Say so in your write-up.

API key: set COHERE_API_KEY in your environment. Never commit it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


class CohereReranker:
    def __init__(
        self,
        model: str = "rerank-v3.5",  # model names change: check Cohere's docs
        api_key: str | None = None,
        cache_dir: str | Path | None = "cache/cohere_rerank",
        min_interval: float = 6.5,   # seconds between real API calls (~9 per minute)
        max_retries: int = 5,
        retry_wait: float = 20.0,
        client=None,                 # injectable for tests
        sleep=time.sleep,
    ):
        if client is None:
            import cohere

            key = api_key or os.environ.get("COHERE_API_KEY")
            if not key:
                raise RuntimeError("Set the COHERE_API_KEY environment variable.")
            client = cohere.ClientV2(api_key=key)
        self.model = model
        self.client = client
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.retry_wait = retry_wait
        self.sleep = sleep
        self.api_seconds = 0.0     # total (real or cached) API latency
        self.n_api_calls = 0       # real calls made this session
        self.n_cache_hits = 0
        self._last_call = 0.0

    # ---- cache ----
    def _key(self, query: str, candidates: list[tuple[str, str]]) -> str:
        payload = [self.model, query, [(d, hashlib.md5(t.encode()).hexdigest()) for d, t in candidates]]
        return hashlib.md5(json.dumps(payload).encode()).hexdigest()

    def _read_cache(self, key: str):
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        entry = json.loads(path.read_text())
        return [tuple(r) for r in entry["results"]], entry["latency_s"]

    def _write_cache(self, key: str, results, latency: float) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(
            json.dumps({"results": results, "latency_s": latency})
        )

    # ---- API ----
    def _call(self, query: str, candidates: list[tuple[str, str]]):
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if self._last_call and wait > 0:
            self.sleep(wait)
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.rerank(
                    model=self.model,
                    query=query,
                    documents=[text for _, text in candidates],
                    top_n=len(candidates),
                )
                latency = time.perf_counter() - t0
                self._last_call = time.monotonic()
                self.n_api_calls += 1
                results = [
                    (candidates[r.index][0], float(r.relevance_score)) for r in resp.results
                ]
                return results, latency
            except Exception as e:  # noqa: BLE001
                rate_limited = getattr(e, "status_code", None) == 429
                if not rate_limited or attempt == self.max_retries - 1:
                    raise
                self.sleep(self.retry_wait * (attempt + 1))

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_n: int | None = None,
    ) -> list[tuple[str, float]]:
        """candidates: list of (doc_id, text). Returns (doc_id, score), best first."""
        if not candidates:
            return []
        key = self._key(query, candidates)
        cached = self._read_cache(key)
        if cached is None:
            results, latency = self._call(query, candidates)
            self._write_cache(key, results, latency)
        else:
            results, latency = cached
            self.n_cache_hits += 1
        self.api_seconds += latency
        ranked = sorted(results, key=lambda x: -x[1])
        return ranked if top_n is None else ranked[:top_n]
