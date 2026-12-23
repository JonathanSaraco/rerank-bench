"""Run every configuration and write a results table.

Usage:
    uv run python scripts/run_eval.py --max-queries 50 --max-docs 500   # quick debug
    uv run python scripts/run_eval.py                                   # full SciFact
    uv run python scripts/run_eval.py --pool 20                         # smaller rerank pool
    uv run python scripts/run_eval.py --cohere                          # add Cohere Rerank rows
    uv run python scripts/run_eval.py --cohere --cohere-bases bm25,dense,hybrid
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from rerank_bench.bm25 import BM25Retriever
from rerank_bench.data import load_beir
from rerank_bench.dense import DenseRetriever
from rerank_bench.fusion import rrf
from rerank_bench.metrics import evaluate, mrr_at_k, ndcg_at_k
from rerank_bench.rerank import Reranker

Run = dict[str, list[tuple[str, float]]]  # query_id -> [(doc_id, score)], best first

BASE_NAMES = {"bm25": "bm25", "dense": "dense", "hybrid": "hybrid (RRF)"}


def parse_bases(spec: str) -> list[str]:
    """'bm25,dense' -> ['bm25', 'dense'] (names as they appear in the results table)."""
    names = []
    for part in spec.split(","):
        part = part.strip().lower()
        if part not in BASE_NAMES:
            raise ValueError(f"Unknown base '{part}'. Choose from {sorted(BASE_NAMES)}.")
        names.append(BASE_NAMES[part])
    return names


def search_all(search_fn, queries: dict[str, str], k: int) -> tuple[Run, float]:
    """Run a search function over all queries. Returns (run, avg ms per query)."""
    t0 = time.perf_counter()
    run = {qid: search_fn(q, k) for qid, q in queries.items()}
    return run, (time.perf_counter() - t0) * 1000 / len(queries)


def rerank_all(
    reranker: Reranker, first_stage: Run, queries: dict[str, str],
    docs: dict[str, str], pool: int,
) -> tuple[Run, float]:
    t0 = time.perf_counter()
    run = {}
    for qid, ranked in first_stage.items():
        candidates = [(d, docs[d]) for d, _ in ranked[:pool]]
        run[qid] = reranker.rerank(queries[qid], candidates)
    return run, (time.perf_counter() - t0) * 1000 / len(queries)


def ids_only(run: Run) -> dict[str, list[str]]:
    return {qid: [d for d, _ in ranked] for qid, ranked in run.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="beir/scifact/test")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--pool", type=int, default=50, help="candidates passed to the reranker")
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cpu", help="cpu, mps, or cuda")
    p.add_argument("--cohere", action="store_true",
                   help="also run Cohere Rerank (needs COHERE_API_KEY; real calls are cached)")
    p.add_argument("--cohere-model", default="rerank-v3.5")
    p.add_argument("--cohere-bases", default="dense",
                   help="first stages to rerank with Cohere: comma list of bm25,dense,hybrid "
                        "(one API call per query per base)")
    p.add_argument("--cohere-interval", type=float, default=6.5,
                   help="seconds between real API calls (trial keys are rate limited)")
    args = p.parse_args()

    cohere_bases = parse_bases(args.cohere_bases) if args.cohere else []

    data = load_beir(args.dataset, args.max_queries, args.max_docs)
    print(f"{len(data.docs)} docs, {len(data.queries)} queries, pool={args.pool}")
    doc_ids, texts = list(data.docs), list(data.docs.values())
    depth = max(args.pool, 100)  # keep 100 deep so recall@100 is meaningful

    # --- First stages ---
    bm25 = BM25Retriever()
    bm25.index(doc_ids, texts)
    dense = DenseRetriever(args.embed_model, device=args.device)
    dense.index(doc_ids, texts)

    runs: dict[str, tuple[Run, float, float]] = {}  # name -> (run, first_stage_ms, rerank_ms)
    bm25_run, bm25_ms = search_all(bm25.search, data.queries, depth)
    dense_run, dense_ms = search_all(dense.search, data.queries, depth)
    hybrid_run = {
        qid: rrf([bm25_run[qid], dense_run[qid]], top_n=depth) for qid in data.queries
    }
    hybrid_ms = bm25_ms + dense_ms  # fusion cost is negligible
    runs["bm25"] = (bm25_run, bm25_ms, 0.0)
    runs["dense"] = (dense_run, dense_ms, 0.0)
    runs["hybrid (RRF)"] = (hybrid_run, hybrid_ms, 0.0)

    # --- Rerank each first stage ---
    reranker = Reranker(args.rerank_model, device=args.device)
    for name, (run, ms, _) in list(runs.items()):
        reranked, rr_ms = rerank_all(reranker, run, data.queries, data.docs, args.pool)
        runs[f"{name} + rerank"] = (reranked, ms, rr_ms)

    # --- Optional: Cohere Rerank on selected first stages ---
    if args.cohere:
        from rerank_bench.cohere_rerank import CohereReranker

        co = CohereReranker(args.cohere_model, min_interval=args.cohere_interval)
        for name in cohere_bases:
            run, ms, _ = runs[name]
            api_before = co.api_seconds
            cohere_run: Run = {}
            for qid, ranked in run.items():
                cands = [(d, data.docs[d]) for d, _ in ranked[: args.pool]]
                cohere_run[qid] = co.rerank(data.queries[qid], cands)
            # network + server time per query; NOT comparable to local CPU inference time
            api_ms = (co.api_seconds - api_before) * 1000 / len(data.queries)
            runs[f"{name} + cohere"] = (cohere_run, ms, api_ms)
        print(f"Cohere: {co.n_api_calls} real calls, {co.n_cache_hits} cache hits")

    # --- Evaluate ---
    rows = []
    for name, (run, ms, rr_ms) in runs.items():
        scores = evaluate(ids_only(run), data.qrels, ks_recall=(10, 100))
        rows.append({"config": name, **scores, "first_stage_ms": ms, "rerank_ms": rr_ms})
    df = pd.DataFrame(rows).round(4)
    df["first_stage_ms"] = df["first_stage_ms"].round(1)
    df["rerank_ms"] = df["rerank_ms"].round(1)

    print()
    print(df.to_string(index=False))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    print(f"\nSaved {out / 'results.csv'}")

    # Per-query scores, for paired significance tests (scripts/compare_configs.py)
    pq_rows = []
    for name, (run, _, _) in runs.items():
        run_ids = ids_only(run)
        for qid in data.queries:
            pq_rows.append({
                "config": name, "query_id": qid,
                "ndcg@10": ndcg_at_k(run_ids[qid], data.qrels[qid], 10),
                "mrr@10": mrr_at_k(run_ids[qid], data.qrels[qid], 10),
            })
    pd.DataFrame(pq_rows).to_csv(out / "per_query.csv", index=False)
    print(f"Saved {out / 'per_query.csv'}")
    print(
        f"Note: reranked recall@100 is capped by pool={args.pool}; "
        "compare nDCG@10 and MRR@10 across rows."
    )
    if args.cohere:
        print("Note: Cohere rerank_ms is network + server time, not local CPU time.")


if __name__ == "__main__":
    main()
