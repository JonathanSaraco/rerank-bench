"""Can an NLI model tell PRO arguments from CON arguments at all? (No retrieval involved.)

For each claim, score every labeled PRO and CON argument with
    stance_score = P(entailment) - P(contradiction)
and measure how well that score separates PRO from CON with AUROC
(0.5 = chance, 1.0 = perfect, below 0.5 = backwards).

Two variants are run, because the retrieval dataset prepends the claim to every
document ("<claim>. <argument text>"). That puts the claim verbatim in every
premise, which could inflate entailment for both sides:
    as indexed             - documents exactly as the retrieval run saw them
    claim prefix removed   - only the argument text

Usage:
    uv run python scripts/stance_auroc.py
    uv run python scripts/stance_auroc.py --max-per-side 50     # faster
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from rerank_bench.argsme import load_stance_dataset
from rerank_bench.diagnostics import auroc, bootstrap_auroc_ci, strip_claim_prefix


def main() -> None:
    import pandas as pd

    from rerank_bench.nli import NliReranker

    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/stance_dataset.json")
    p.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-small")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-per-side", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    data = load_stance_dataset(args.data)
    nli = NliReranker(args.nli_model, device=args.device)
    rng = random.Random(args.seed)

    # One entry per claim: its PRO and CON documents (the qrels of the pro / con queries).
    claim_ids = sorted({q.rsplit(":", 1)[0] for q in data.queries})

    rows = []
    pooled = {"as indexed": ([], []), "claim prefix removed": ([], [])}

    for cid in claim_ids:
        claim = data.claims[f"{cid}:pro"]
        pro_ids = sorted(data.qrels[f"{cid}:pro"])
        con_ids = sorted(data.qrels[f"{cid}:con"])
        rng.shuffle(pro_ids)
        rng.shuffle(con_ids)
        pro_ids, con_ids = pro_ids[: args.max_per_side], con_ids[: args.max_per_side]

        variants = {
            "as indexed": lambda t: t,
            "claim prefix removed": lambda t: strip_claim_prefix(t, claim),
        }
        for vname, fix in variants.items():
            t0 = time.perf_counter()
            pro_scores = nli.score_stance(claim, [fix(data.docs[d]) for d in pro_ids])
            con_scores = nli.score_stance(claim, [fix(data.docs[d]) for d in con_ids])
            pooled[vname][0].extend(pro_scores)
            pooled[vname][1].extend(con_scores)
            lo, hi = bootstrap_auroc_ci(pro_scores, con_scores)
            rows.append({
                "claim": cid, "variant": vname,
                "n_pro": len(pro_ids), "n_con": len(con_ids),
                "mean_score_pro": float(pro_scores.mean()),
                "mean_score_con": float(con_scores.mean()),
                "auroc": auroc(pro_scores, con_scores),
                "ci_low": lo, "ci_high": hi,
            })
            print(f"{cid:28s} {vname:22s} AUROC={rows[-1]['auroc']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  ({time.perf_counter() - t0:.0f}s)")

    # Pooled over all claims (scores from different claims are mixed, so read with care).
    for vname, (pro, con) in pooled.items():
        lo, hi = bootstrap_auroc_ci(pro, con)
        rows.append({
            "claim": "ALL (pooled)", "variant": vname,
            "n_pro": len(pro), "n_con": len(con),
            "mean_score_pro": sum(pro) / len(pro), "mean_score_con": sum(con) / len(con),
            "auroc": auroc(pro, con), "ci_low": lo, "ci_high": hi,
        })

    df = pd.DataFrame(rows).round(3)
    print()
    print(df.to_string(index=False))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "stance_auroc.csv", index=False)
    print(f"\nSaved {out / 'stance_auroc.csv'}")


if __name__ == "__main__":
    main()
