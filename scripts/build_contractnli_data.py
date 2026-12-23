"""Turn a ContractNLI split into a stance test set.

Download the dataset once (CC BY 4.0, terms at https://stanfordnlp.github.io/contract-nli/):
    curl -L https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip \
        -o cache/contract-nli.zip

Usage (make decisions on dev, report test):
    uv run python scripts/build_contractnli_data.py --split dev
    uv run python scripts/run_stance_eval.py --data cache/contractnli_dev.json \
        --out results/contractnli_dev
"""
from __future__ import annotations

import argparse

from rerank_bench.argsme import save_stance_dataset
from rerank_bench.contractnli import SPLITS, build_contractnli_dataset, load_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="cache/contract-nli.zip")
    p.add_argument("--split", default="dev", choices=SPLITS)
    p.add_argument("--min-per-side", type=int, default=5)
    p.add_argument("--out", help="default: cache/contractnli_<split>.json")
    args = p.parse_args()

    raw = load_split(args.zip, args.split)
    ds = build_contractnli_dataset(raw, min_per_side=args.min_per_side)
    out = args.out or f"cache/contractnli_{args.split}.json"
    save_stance_dataset(ds, out)

    print(f"{len(raw['documents'])} contracts, {len(ds.docs)} clauses, "
          f"{len(ds.queries)} queries -> {out}")
    for qid in ds.queries:
        if qid.endswith(":pro"):
            print(f"  {qid[:-4]:7s} {len(ds.qrels[qid]):4d} support {len(ds.wrong_side[qid]):4d} "
                  f"contradict  {ds.claims[qid]}")


if __name__ == "__main__":
    main()
