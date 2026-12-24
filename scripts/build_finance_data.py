"""Build the bullish/bearish news sets (forex and SEntFiN).

Download once (the text is not redistributed in this repo):
    forex:   https://zenodo.org/records/7976208 (CC BY 4.0)
             sentiment_annotated_with_texts.csv -> cache/forex/
    SEntFiN: https://github.com/pyRis/SEntFiN (MIT), commit eba4361
             SEntFiN.csv -> cache/sentfin/

Usage:
    uv run python scripts/build_finance_data.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rerank_bench.argsme import StanceDataset, save_stance_dataset
from rerank_bench.finance import build_forex_dataset, build_sentfin_dataset, mixed_headlines

csv.field_size_limit(10**9)


def read(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report(name: str, ds: StanceDataset, mixed: set[str] = frozenset()) -> None:
    save_stance_dataset(ds, f"cache/{name}.json")
    print(f"\n{name}: {len(ds.docs)} headlines, {len(ds.queries) // 2} claims -> cache/{name}.json")
    for q in ds.queries:
        if q.endswith(":pro"):
            labelled = [*ds.qrels[q], *ds.wrong_side[q]]
            n_mixed = sum(ds.docs[d].lower() in mixed for d in labelled)
            print(f"  {len(ds.qrels[q]):4d} bullish {len(ds.wrong_side[q]):4d} bearish "
                  f"{n_mixed:3d} mixed  {ds.claims[q]}")


def main() -> None:
    claims = json.loads(Path("finance_claims.json").read_text())
    forex = read("cache/forex/sentiment_annotated_with_texts.csv")
    sentfin = read("cache/sentfin/SEntFiN.csv")
    mixed = mixed_headlines(sentfin)
    for suffix, hard in (("", False), ("_no_direction", True)):
        report(f"forex{suffix}",
               build_forex_dataset(forex, claims["forex"], no_direction_words=hard))
        for split in ("dev", "eval"):
            report(f"sentfin_{split}{suffix}", build_sentfin_dataset(
                sentfin, claims["entities"], split, no_direction_words=hard), mixed)


if __name__ == "__main__":
    main()
