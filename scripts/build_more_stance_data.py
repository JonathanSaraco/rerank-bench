"""Build the larger debate set (IBM) and the merger agreement set (MAUD).

Download once (the text is not redistributed in this repo):
    IBM:  https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k
          train.csv, dev.csv, test.csv -> cache/ibm_arg30k/
    MAUD: https://huggingface.co/datasets/theatticusproject/maud  (folder MAUD_v1, CC BY 4.0)
          MAUD_train.csv, MAUD_dev.csv, MAUD_test.csv -> cache/maud/{train,dev,test}.csv

Usage:
    uv run python scripts/build_more_stance_data.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rerank_bench.argsme import StanceDataset, save_stance_dataset
from rerank_bench.ibm_args import build_ibm_dataset
from rerank_bench.maud import build_maud_dataset

csv.field_size_limit(10**9)  # some merger excerpts are very long


def read_all(folder: str) -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        with open(Path(folder) / f"{split}.csv", newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def report(name: str, ds: StanceDataset) -> None:
    save_stance_dataset(ds, f"cache/{name}.json")
    print(f"\n{name}: {len(ds.docs)} docs, {len(ds.queries) // 2} claims -> cache/{name}.json")
    for q in ds.queries:
        if q.endswith(":pro"):
            print(f"  {len(ds.qrels[q]):4d} for {len(ds.wrong_side[q]):4d} against  {ds.claims[q]}")


def main() -> None:
    ibm = read_all("cache/ibm_arg30k")
    report("ibm_dev", build_ibm_dataset(ibm, {"dev"}))
    report("ibm_eval", build_ibm_dataset(ibm, {"train", "test"}))  # nothing here is trained
    report("ibm_eval_reasons", build_ibm_dataset(ibm, {"train", "test"}, reasons_only=True))
    maud = read_all("cache/maud")
    # Same excerpts in both sets. The second seven statements were written after the first were scored.
    for name, file in (("maud", "maud_statements.json"), ("maud_new", "maud_statements_new.json")):
        report(name, build_maud_dataset(maud, json.loads(Path(file).read_text())))


if __name__ == "__main__":
    main()
