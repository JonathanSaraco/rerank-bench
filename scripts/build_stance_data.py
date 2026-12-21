"""Build and save the stance test set from a claims file.

claims.json example (copy conclusion strings EXACTLY from explore_argsme.py output):
[
  {"id": "death_penalty", "conclusion": "Abolish the death penalty"},
  {"id": "abortion", "conclusion": "Abortion"}
]

Usage:
    uv run python scripts/build_stance_data.py --claims claims.json
"""
from __future__ import annotations

import argparse
import json

from rerank_bench.argsme import build_stance_dataset, iter_argsme, save_stance_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="argsme/2020-04-01")
    p.add_argument("--claims", default="claims.json")
    p.add_argument("--out", default="data/stance_dataset.json")
    p.add_argument("--distractors", type=int, default=2000)
    p.add_argument("--min-per-side", type=int, default=5)
    args = p.parse_args()

    with open(args.claims) as f:
        claims = json.load(f)

    ds = build_stance_dataset(
        iter_argsme(args.dataset),
        claims,
        n_distractors=args.distractors,
        min_per_side=args.min_per_side,
    )
    save_stance_dataset(ds, args.out)

    print(f"{len(ds.docs)} docs, {len(ds.queries)} queries -> {args.out}")
    for qid, rel in ds.qrels.items():
        print(f"  {qid}: {len(rel)} relevant, {len(ds.wrong_side[qid])} opposite-stance")


if __name__ == "__main__":
    main()