"""Look at args.me and find claims with plenty of PRO and CON arguments.

Usage:
    uv run python scripts/explore_argsme.py --keyword "death penalty"
    uv run python scripts/explore_argsme.py --keyword abortion --keyword "gun control"
"""
from __future__ import annotations

import argparse

import ir_datasets

from rerank_bench.argsme import conclusion_counts, iter_argsme


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="argsme/2020-04-01")
    p.add_argument("--keyword", action="append", default=[])
    p.add_argument("--limit", type=int, default=None, help="only scan the first N docs (quick test)")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()

    # 1. Show the raw fields so you can verify the loader's assumptions.
    first = next(iter(ir_datasets.load(args.dataset).docs_iter()))
    print("Doc fields:", getattr(first, "_fields", "?"))
    print("Premises sample:", getattr(first, "premises", None))
    print()

    # 2. One pass over the corpus, collecting records for all keywords.
    records = list(iter_argsme(args.dataset, limit=args.limit))
    print(f"{len(records)} arguments with a usable stance")

    for kw in args.keyword:
        print(f"\n=== conclusions containing '{kw}' (conclusion | PRO | CON) ===")
        for concl, n_pro, n_con in conclusion_counts(records, kw, top=args.top):
            print(f"{n_pro:5d} PRO {n_con:5d} CON | {concl}")

    print("\nPick conclusions with many PRO *and* CON, then copy the EXACT strings into claims.json.")


if __name__ == "__main__":
    main()