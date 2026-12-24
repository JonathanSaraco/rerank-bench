"""NLI against FinBERT on the financial news sets. Run after run_stance_eval.py --finbert.

1. Side margin, NLI minus FinBERT, paired by claim (hybrid search, sign-flip test over claims).
2. Mixed headlines: when one headline is good for A and bad for B, does the model score it higher
   for A than for B? FinBERT never sees the claim, so it always ties (0.5).

Usage:
    uv run python scripts/compare_finance.py
    uv run python scripts/compare_finance.py --suffix _fullquery
"""
from __future__ import annotations

import argparse

import pandas as pd

from rerank_bench.argsme import load_stance_dataset
from rerank_bench.diagnostics import sign_flip_p
from rerank_bench.nli import NliReranker

SETS = ("sentfin_eval", "sentfin_eval_no_direction", "forex", "forex_no_direction")


def mixed_pairs(data) -> list[tuple[str, str, str]]:
    """(headline id, claim it is good for, claim it is bad for)."""
    good, bad = {}, {}
    for qid in data.queries:
        if qid.endswith(":pro"):
            for d in data.qrels[qid]:
                good.setdefault(d, []).append(data.claims[qid])
            for d in data.wrong_side[qid]:
                bad.setdefault(d, []).append(data.claims[qid])
    return [(d, g, b) for d in sorted(good) for g in good[d] for b in bad.get(d, [])]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suffix", default="", help="read results/<set><suffix>")
    args = p.parse_args()

    print("Side margin@10, hybrid search")
    for name in SETS:
        m = pd.read_csv(f"results/{name}{args.suffix}/stance_margin_per_claim.csv", index_col=0)
        nli, fin = m["hybrid (RRF) + nli"], m["hybrid (RRF) + finbert"]
        diff = nli - fin
        print(f"  {name:28s} NLI {nli.mean():+.3f}  FinBERT {fin.mean():+.3f}  "
              f"difference {diff.mean():+.3f}  NLI better on {(diff > 0).sum()}, "
              f"worse on {(diff < 0).sum()} of {len(diff)}  p={sign_flip_p(diff):.4f}")

    model = NliReranker()
    for name in SETS[:2]:
        data = load_stance_dataset(f"cache/{name}.json")
        pairs = mixed_pairs(data)
        wins = 0.0
        for d, g, b in pairs:
            hi = model.score_stance(g, [data.docs[d]])[0]
            lo = model.score_stance(b, [data.docs[d]])[0]
            wins += 1.0 if hi > lo else 0.5 if hi == lo else 0.0
        if pairs:
            print(f"\nMixed headlines, {name}: NLI puts the right asset higher in "
                  f"{wins:g}/{len(pairs)} pairs ({len({d for d, _, _ in pairs})} headlines)")


if __name__ == "__main__":
    main()
