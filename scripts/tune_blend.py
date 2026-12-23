"""Choose how to combine the relevance reranker (MiniLM) with the stance reranker (NLI).

Compares rank fusion and several blend weights for each first stage. Run it on data you will NOT
report: here, the ContractNLI train and dev splits, never test.

Usage:
    uv run python scripts/tune_blend.py --data cache/contractnli_train.json
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from rerank_bench.argsme import load_stance_dataset
from rerank_bench.bm25 import BM25Retriever
from rerank_bench.dense import DenseRetriever
from rerank_bench.diagnostics import strip_claim_prefix
from rerank_bench.fusion import blend, rrf
from rerank_bench.metrics import evaluate
from rerank_bench.nli import NliReranker
from rerank_bench.rerank import Reranker

# Reuse the exact metric definitions from the evaluation script next to this one.
_spec = importlib.util.spec_from_file_location(
    "run_stance_eval", Path(__file__).with_name("run_stance_eval.py"))
_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval)

WEIGHTS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)  # share given to NLI


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="cache/contractnli_train.json")
    p.add_argument("--pool", type=int, default=50)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    data = load_stance_dataset(args.data)
    ids, texts = list(data.docs), list(data.docs.values())
    depth = max(args.pool, 100)
    print(f"{len(ids)} docs, {len(data.queries)} queries, pool={args.pool}")
    bm25, dense = BM25Retriever(), DenseRetriever(device=args.device)
    bm25.index(ids, texts)
    dense.index(ids, texts)
    minilm, nli = Reranker(device=args.device), NliReranker(device=args.device)

    runs: dict[str, dict[str, dict[str, list[str]]]] = {}
    for qid, query in data.queries.items():
        first = {"bm25": bm25.search(query, depth), "dense": dense.search(query, depth)}
        first["hybrid (RRF)"] = rrf([first["bm25"], first["dense"]], top_n=depth)
        claim, side = data.claims[qid], qid.rsplit(":", 1)[1]
        for base, ranked in first.items():
            pool = [d for d, _ in ranked[: args.pool]]
            rel = minilm.rerank(query, [(d, data.docs[d]) for d in pool])
            stance = nli.rerank(
                claim, side, [(d, strip_claim_prefix(data.docs[d], claim)) for d in pool])
            mixes = {f"w={w}": blend(rel, stance, w) for w in WEIGHTS}
            mixes["rank fusion"] = rrf([rel, stance])
            for mix, out in mixes.items():
                runs.setdefault(base, {}).setdefault(mix, {})[qid] = [d for d, _ in out]

    rows = []
    for base, mixes in runs.items():
        for mix, run in mixes.items():
            b = _eval.stance_breakdown(run, data.qrels, data.wrong_side)
            rows.append({"first stage": base, "mix": mix,
                         "ndcg@10": evaluate(run, data.qrels)["ndcg@10"],
                         "side_margin": b["side_margin"], "on_claim": b["on_claim"]})
    df = pd.DataFrame(rows).round(3)
    for col in ("ndcg@10", "side_margin", "on_claim"):
        print(f"\n{col}")
        print(df.pivot(index="mix", columns="first stage", values=col).to_string())


if __name__ == "__main__":
    main()
