"""Load a BEIR dataset (default: SciFact) via ir_datasets."""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Dataset:
    docs: dict[str, str]                 # doc_id -> "title text"
    queries: dict[str, str]              # query_id -> query text
    qrels: dict[str, dict[str, int]]     # query_id -> {doc_id: relevance}


def load_beir(
    name: str = "beir/scifact/test",
    max_queries: int | None = None,
    max_docs: int | None = None,
    seed: int = 0,
) -> Dataset:
    """Load a dataset, optionally shrunk to a small debugging subset.

    Subsetting keeps every relevant doc for the kept queries, then fills the
    rest of the corpus with random distractors. Without this, a random doc
    subset would drop the answers and make every metric meaningless.
    """
    import ir_datasets  # imported here so metrics tests don't need it

    ds = ir_datasets.load(name)

    qrels: dict[str, dict[str, int]] = {}
    for qr in ds.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = qr.relevance

    queries = {q.query_id: q.text for q in ds.queries_iter() if q.query_id in qrels}
    qrels = {qid: qrels[qid] for qid in queries}

    if max_queries is not None:
        keep = sorted(queries)[:max_queries]
        queries = {qid: queries[qid] for qid in keep}
        qrels = {qid: qrels[qid] for qid in keep}

    docs = {d.doc_id: f"{getattr(d, 'title', '')} {d.text}".strip() for d in ds.docs_iter()}

    if max_docs is not None:
        must_keep = {d for r in qrels.values() for d, rel in r.items() if rel > 0}
        must_keep &= docs.keys()
        others = sorted(docs.keys() - must_keep)
        random.Random(seed).shuffle(others)
        n_fill = max(max_docs - len(must_keep), 0)
        keep_ids = must_keep | set(others[:n_fill])
        docs = {d: t for d, t in docs.items() if d in keep_ids}

    return Dataset(docs=docs, queries=queries, qrels=qrels)


if __name__ == "__main__":
    data = load_beir(max_queries=50, max_docs=500)
    print(f"{len(data.docs)} docs, {len(data.queries)} queries")
    qid = next(iter(data.queries))
    print("Example query:", data.queries[qid])
    print("Relevant docs:", data.qrels[qid])
