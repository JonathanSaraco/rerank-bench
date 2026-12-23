"""Paired significance tests: is "X + rerank" really different from "X"?

Reads results/<run>/per_query.csv (written by run_eval.py) and, for every config named
"<base> + <something>", compares it with <base> using a paired bootstrap over queries.

Usage:
    uv run python scripts/compare_configs.py --dir results/fiqa_full_minilm
    uv run python scripts/compare_configs.py --dir results/fiqa_full_minilm --metric mrr@10
    uv run python scripts/compare_configs.py --dir results/fiqa_full_minilm \
        --a "dense + rerank" --b "dense + cohere"        # any custom pair
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rerank_bench.diagnostics import paired_bootstrap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="folder containing per_query.csv")
    p.add_argument("--metric", default="ndcg@10", choices=["ndcg@10", "mrr@10"])
    p.add_argument("--a", help="baseline config (with --b: compare just this pair)")
    p.add_argument("--b", help="config to compare against the baseline")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()

    df = pd.read_csv(Path(args.dir) / "per_query.csv")
    wide = df.pivot(index="query_id", columns="config", values=args.metric)

    if args.a and args.b:
        pairs = [(args.a, args.b)]
    else:
        pairs = [(c.split(" + ")[0], c) for c in wide.columns if " + " in c]

    rows = []
    for a, b in pairs:
        mean, lo, hi, up, down, tied = paired_bootstrap(wide[a], wide[b], n_boot=args.n_boot)
        rows.append({
            "baseline": a, "compared": b, f"mean_diff_{args.metric}": mean,
            "ci_low": lo, "ci_high": hi,
            "better": up, "worse": down, "tied": tied,
            "excludes_zero": bool(lo > 0 or hi < 0),
        })
    out = pd.DataFrame(rows).round(4)
    print(f"{len(wide)} queries, paired bootstrap, 95% interval on (compared - baseline)\n")
    print(out.to_string(index=False))
    print("\nWith several comparisons, one or two can look significant by chance: don't cherry-pick.")


if __name__ == "__main__":
    main()
