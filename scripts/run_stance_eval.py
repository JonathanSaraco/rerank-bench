"""Run BM25 / dense / hybrid, each with and without reranking, on the stance test set.

Usage:
    uv run python scripts/run_stance_eval.py                  # uses data/stance_dataset.json
    uv run python scripts/run_stance_eval.py --pool 20
    uv run python scripts/run_stance_eval.py --device cpu     # default; mps ran out of memory earlier

Columns (all @10):
    ndcg / mrr / recall      standard ranking quality vs. the stance labels
    wrong_side               share of the top 10 arguing the OPPOSITE side (lower = better)
    on_claim                 share of the top 10 about the right claim at all (either side)
    right_side_share         of the on-claim results, the share on the correct side
                             (0.5 = stance-blind, 1.0 = perfect). Queries with no on-claim
                             results are skipped, which unbalances the pro/con pairs, so
                             don't rely on it when on_claim is low.
    side_margin              (right side - wrong side) / 10, averaged over every query.
                             Exactly 0 for any system that ranks the same way for both sides,
                             even when one side has far more documents.
"""
from __future__ import annotations

import argparse
import time
from statistics import mean

from rerank_bench.argsme import load_stance_dataset
from rerank_bench.diagnostics import sign_flip_p, strip_claim_prefix
from rerank_bench.fusion import rrf
from rerank_bench.metrics import evaluate, mean_wrong_side_rate


def stance_breakdown(
    run_ids: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    wrong_side: dict[str, set[str]],
    k: int = 10,
) -> dict[str, float]:
    """on_claim: share of the top k on the query's claim. right_side_share: among those, share on the right side.

    Why both: a low wrong_side rate can just mean the system returned off-topic docs.
    """
    on_claim, right_share, margin = [], [], []
    for qid, rel in qrels.items():
        top = run_ids.get(qid, [])[:k]
        right = sum(1 for d in top if rel.get(d, 0) > 0)
        wrong = sum(1 for d in top if d in wrong_side[qid])
        on_claim.append((right + wrong) / k)
        margin.append((right - wrong) / k)
        if right + wrong > 0:
            right_share.append(right / (right + wrong))
    return {
        "on_claim": mean(on_claim) if on_claim else 0.0,
        "right_side_share": mean(right_share) if right_share else 0.0,
        "side_margin": mean(margin) if margin else 0.0,
    }


def per_claim_breakdown(
    run_ids: dict[str, list[str]],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    wrong_side: dict[str, set[str]],
    metric: str = "right_side_share",
    k: int = 10,
) -> dict[str, float]:
    """One stance_breakdown metric for each claim (its pro and con queries pooled)."""
    out = {}
    for cid in sorted({q.rsplit(":", 1)[0] for q in queries}):
        qs = [q for q in queries if q.rsplit(":", 1)[0] == cid]
        out[cid] = stance_breakdown(
            {q: run_ids.get(q, []) for q in qs},
            {q: qrels[q] for q in qs},
            {q: wrong_side[q] for q in qs},
            k=k,
        )[metric]
    return out


def search_all(search_fn, queries, k):
    t0 = time.perf_counter()
    run = {qid: search_fn(q, k) for qid, q in queries.items()}
    return run, (time.perf_counter() - t0) * 1000 / len(queries)


def rerank_all(reranker, first_stage, queries, docs, pool):
    t0 = time.perf_counter()
    run = {}
    for qid, ranked in first_stage.items():
        candidates = [(d, docs[d]) for d, _ in ranked[:pool]]
        run[qid] = reranker.rerank(queries[qid], candidates)
    return run, (time.perf_counter() - t0) * 1000 / len(queries)


def ids_only(run):
    return {qid: [d for d, _ in ranked] for qid, ranked in run.items()}


def main() -> None:
    import json
    from pathlib import Path

    import pandas as pd

    from rerank_bench.bm25 import BM25Retriever
    from rerank_bench.dense import DenseRetriever
    from rerank_bench.nli import NliReranker
    from rerank_bench.rerank import Reranker
    from rerank_bench.sentiment import SentimentReranker

    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/stance_dataset.json")
    p.add_argument("--pool", type=int, default=50)
    p.add_argument("--device", default="cpu")
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-small")
    p.add_argument("--skip-nli", action="store_true")
    p.add_argument("--finbert", action="store_true",
                   help="also rerank by FinBERT sentiment, which ignores the claim (financial news)")
    p.add_argument("--cohere", action="store_true",
                   help="also run Cohere Rerank (needs COHERE_API_KEY; real calls are cached)")
    p.add_argument("--cohere-model", default="rerank-v3.5")
    p.add_argument("--cohere-interval", type=float, default=6.5,
                   help="seconds between real API calls (trial keys are rate limited)")
    p.add_argument("--full-query-search", action="store_true",
                   help="search with the full query even if the data has a shorter search text")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    data = load_stance_dataset(args.data)
    print(f"{len(data.docs)} docs, {len(data.queries)} queries, pool={args.pool}")
    doc_ids, texts = list(data.docs), list(data.docs.values())
    depth = max(args.pool, 100)

    bm25 = BM25Retriever()
    bm25.index(doc_ids, texts)
    dense = DenseRetriever(args.embed_model, device=args.device)
    dense.index(doc_ids, texts)

    runs = {}
    # Rerankers always read the full query; only the first-stage search uses the shorter text.
    short = {} if args.full_query_search else data.search
    search_text = {q: short.get(q, text) for q, text in data.queries.items()}
    bm25_run, bm25_ms = search_all(bm25.search, search_text, depth)
    dense_run, dense_ms = search_all(dense.search, search_text, depth)
    hybrid_run = {q: rrf([bm25_run[q], dense_run[q]], top_n=depth) for q in data.queries}
    runs["bm25"] = (bm25_run, bm25_ms, 0.0)
    runs["dense"] = (dense_run, dense_ms, 0.0)
    runs["hybrid (RRF)"] = (hybrid_run, bm25_ms + dense_ms, 0.0)

    reranker = Reranker(args.rerank_model, device=args.device)
    for name, (run, ms, _) in list(runs.items()):
        reranked, rr_ms = rerank_all(reranker, run, data.queries, data.docs, args.pool)
        runs[f"{name} + rerank"] = (reranked, ms, rr_ms)

    def add_fused(relevance: str, stance: str, name: str) -> None:
        """Equal-weight rank fusion of two rerankings of the same candidates (tune_blend.py)."""
        rel_run, ms, rel_ms = runs[relevance]
        stance_run, _, stance_ms = runs[stance]
        fused = {q: rrf([rel_run[q], stance_run[q]]) for q in data.queries}
        runs[name] = (fused, ms, rel_ms + stance_ms)

    def add_stance(model, label: str) -> None:
        """Rerank dense and hybrid with a model that is given the claim and the side separately."""
        for base in ("dense", "hybrid (RRF)"):
            run, ms, _ = runs[base]
            t0 = time.perf_counter()
            out_run = {}
            for qid, ranked in run.items():
                side = qid.rsplit(":", 1)[1]  # "pro" or "con"
                # The model sees the argument only: the indexed text starts with the claim itself,
                # which hands the model the hypothesis (see scripts/stance_auroc.py).
                cands = [
                    (d, strip_claim_prefix(data.docs[d], data.claims[qid]))
                    for d, _ in ranked[: args.pool]
                ]
                out_run[qid] = model.rerank(data.claims[qid], side, cands)
            stance_ms = (time.perf_counter() - t0) * 1000 / len(data.queries)
            runs[f"{base} + {label}"] = (out_run, ms, stance_ms)
            add_fused(f"{base} + rerank", f"{base} + {label}", f"{base} + rerank + {label}")

    if not args.skip_nli:
        add_stance(NliReranker(args.nli_model, device=args.device), "nli")
    if args.finbert:
        add_stance(SentimentReranker(device=args.device), "finbert")

    if args.cohere:
        from rerank_bench.cohere_rerank import CohereReranker

        co = CohereReranker(args.cohere_model, min_interval=args.cohere_interval)
        for base in ("dense", "hybrid (RRF)"):
            run, ms, _ = runs[base]
            api_before = co.api_seconds
            out_run = {}
            for qid, ranked in run.items():
                cands = [(d, data.docs[d]) for d, _ in ranked[: args.pool]]
                out_run[qid] = co.rerank(data.queries[qid], cands)
            # network + server latency per query; NOT comparable to local CPU inference time
            api_ms = (co.api_seconds - api_before) * 1000 / len(data.queries)
            runs[f"{base} + cohere"] = (out_run, ms, api_ms)
            if not args.skip_nli:
                add_fused(f"{base} + cohere", f"{base} + nli", f"{base} + cohere + nli")
        print(f"Cohere: {co.n_api_calls} real calls, {co.n_cache_hits} cache hits")

    rows, top10 = [], {}
    for name, (run, ms, rr_ms) in runs.items():
        run_ids = ids_only(run)
        top10[name] = {q: ids[:10] for q, ids in run_ids.items()}
        std = evaluate(run_ids, data.qrels, ks_recall=(10,))
        row = {
            "config": name,
            "ndcg@10": std["ndcg@10"],
            "mrr@10": std["mrr@10"],
            "recall@10": std["recall@10"],
            "wrong_side@10": mean_wrong_side_rate(run_ids, data.wrong_side, k=10),
            **{f"{k}@10": v for k, v in stance_breakdown(
                run_ids, data.qrels, data.wrong_side, k=10).items()},
            "first_stage_ms": round(ms, 1),
            "rerank_ms": round(rr_ms, 1),
        }
        rows.append(row)

    df = pd.DataFrame(rows).round(4)
    print()
    print(df.to_string(index=False))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "stance_results.csv", index=False)
    (out / "stance_top10.json").write_text(json.dumps(top10, indent=1))
    print(f"\nSaved {out / 'stance_results.csv'} and {out / 'stance_top10.json'}")

    for metric, fname, note in (
        ("right_side_share", "stance_per_claim.csv", "0.5 = cannot tell the sides apart"),
        ("side_margin", "stance_margin_per_claim.csv", "0 = cannot tell the sides apart"),
    ):
        per_claim = pd.DataFrame({
            name: per_claim_breakdown(
                ids_only(run), data.queries, data.qrels, data.wrong_side, metric=metric)
            for name, (run, _, _) in runs.items()
        }).round(3)
        print(f"\n{metric}@10 by claim ({note}):")
        print(per_claim.to_string())
        per_claim.to_csv(out / fname)
        print(f"Saved {out / fname}")
        if metric == "side_margin":
            print("\nIs the average side_margin different from 0? (sign-flip test over claims)")
            for name in per_claim:
                v = per_claim[name]
                print(f"  {name:24s} {v.mean():+.3f}  above 0 on {(v > 0).sum()}/{len(v)} claims  "
                      f"p={sign_flip_p(v):.3f}")


if __name__ == "__main__":
    main()
