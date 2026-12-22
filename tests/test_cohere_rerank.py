from types import SimpleNamespace

import pytest

from rerank_bench.cohere_rerank import CohereReranker


class RateLimited(Exception):
    status_code = 429


class Boom(Exception):
    status_code = 500


class StubClient:
    """Scores each doc by its length, so the longest doc ranks first."""

    def __init__(self, fail_first: int = 0, exc=RateLimited):
        self.calls = 0
        self.fail_first = fail_first
        self.exc = exc

    def rerank(self, model, query, documents, top_n):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise self.exc()
        order = sorted(range(len(documents)), key=lambda i: -len(documents[i]))
        return SimpleNamespace(
            results=[
                SimpleNamespace(index=i, relevance_score=len(documents[i]) / 100) for i in order
            ]
        )


CANDS = [("a", "short"), ("b", "a much longer document"), ("c", "medium text")]


def _make(tmp_path, client, **kw):
    return CohereReranker(
        client=client, cache_dir=tmp_path, min_interval=0, sleep=lambda s: None, **kw
    )


def test_orders_by_score_and_maps_ids(tmp_path):
    r = _make(tmp_path, StubClient())
    out = r.rerank("q", CANDS)
    assert [d for d, _ in out] == ["b", "c", "a"]
    assert r.rerank("q", CANDS, top_n=1)[0][0] == "b"


def test_cache_avoids_second_api_call(tmp_path):
    client = StubClient()
    r = _make(tmp_path, client)
    first = r.rerank("q", CANDS)
    second = r.rerank("q", CANDS)
    assert first == second
    assert client.calls == 1 and r.n_cache_hits == 1
    # a different query is a different cache entry
    r.rerank("other query", CANDS)
    assert client.calls == 2


def test_cache_persists_across_instances(tmp_path):
    client = StubClient()
    _make(tmp_path, client).rerank("q", CANDS)
    _make(tmp_path, client).rerank("q", CANDS)
    assert client.calls == 1


def test_retries_on_429_then_succeeds(tmp_path):
    waits = []
    client = StubClient(fail_first=2)
    r = CohereReranker(
        client=client, cache_dir=tmp_path, min_interval=0, retry_wait=10, sleep=waits.append
    )
    assert r.rerank("q", CANDS)[0][0] == "b"
    assert client.calls == 3
    assert waits == [10, 20]  # growing backoff


def test_gives_up_after_max_retries(tmp_path):
    r = _make(tmp_path, StubClient(fail_first=99), max_retries=3)
    with pytest.raises(RateLimited):
        r.rerank("q", CANDS)


def test_non_rate_limit_errors_are_not_retried(tmp_path):
    client = StubClient(fail_first=1, exc=Boom)
    r = _make(tmp_path, client)
    with pytest.raises(Boom):
        r.rerank("q", CANDS)
    assert client.calls == 1


def test_empty_candidates(tmp_path):
    client = StubClient()
    assert _make(tmp_path, client).rerank("q", []) == []
    assert client.calls == 0
