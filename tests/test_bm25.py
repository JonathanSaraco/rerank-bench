from rerank_bench.bm25 import BM25Retriever, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Vaccine IS effective!") == ["vaccine", "effective"]
    assert tokenize("The Vaccine", remove_stopwords=False) == ["the", "vaccine"]


def _toy():
    ids = ["d1", "d2", "d3", "d4"]
    texts = [
        "vaccines train the immune system",
        "stock markets fell sharply today",
        "mRNA vaccine trial results",
        "recipes for sourdough bread",
    ]
    return ids, texts


def test_relevant_doc_ranks_first():
    r = BM25Retriever()
    r.index(*_toy())
    results = r.search("vaccine trial", k=4)
    assert results[0][0] == "d3"  # matches both query terms
    assert len(results) == 4


def test_k_limits_results_and_scores_sorted():
    r = BM25Retriever()
    r.index(*_toy())
    results = r.search("vaccine", k=2)
    assert len(results) == 2
    assert results[0][1] >= results[1][1]


def test_search_before_index_raises():
    import pytest

    with pytest.raises(RuntimeError):
        BM25Retriever().search("anything")
