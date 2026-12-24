"""Use an LLM as the stance reranker, on the same 50 hybrid candidates the NLI models were given.

Candidates are ranked by P(supports) - P(contradicts), reversed for opposing queries, as for NLI.
Each (statement, text) pair is judged once and saved; answers from llm_judge.py are reused.

Usage:
    uv run python scripts/llm_rerank.py --set maud --dry-run     # count the new texts, no calls
    uv run python scripts/llm_rerank.py --set maud               # needs DEEPSEEK_API_KEY

Local model: it runs in its own environment, so this script lists the texts it still has to judge
and prints the command that judges them. Run that, then run this again for the scores.
    uv run python scripts/llm_rerank.py --set maud --model mlx-community/Qwen3.5-9B-MLX-4bit
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from llm_judge import DeepSeekJudge, build_prompt, judge_text
from run_stance_eval import ids_only, per_claim_breakdown, rerank_all, search_all, stance_breakdown

from rerank_bench.argsme import load_stance_dataset
from rerank_bench.bm25 import BM25Retriever
from rerank_bench.dense import DenseRetriever
from rerank_bench.diagnostics import sign_flip_p
from rerank_bench.fusion import rrf
from rerank_bench.metrics import evaluate
from rerank_bench.rerank import Reranker

HYBRID_NLI = "hybrid (RRF) + nli"


def rank_by_stance(candidates: list[str], side: str, answers: dict[str, list]) -> list[tuple[str, float]]:
    """answers: doc id -> [supports, contradicts, neither] for each letter order."""
    mean = np.array([np.mean(answers[d], axis=0) for d in candidates])
    score = (mean[:, 0] - mean[:, 1]) * (1 if side == "pro" else -1)
    return [(candidates[i], float(score[i])) for i in np.argsort(-score, kind="stable")]


def read_answers(path: Path, model: str) -> dict[tuple[str, str], list]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["claim"], r["doc"]): r["probs"] for r in rows if r["model"] == model}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, help="maud or contractnli_test")
    p.add_argument("--model", default="deepseek-v4-pro")
    p.add_argument("--pool", type=int, default=50)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    remote = args.model.startswith("deepseek")
    tag = "deepseek" if remote else "llm"  # the names llm_judge.py's results were saved under
    label = "deepseek" if remote else "local llm"

    data = load_stance_dataset(f"cache/{args.set}.json")
    ids, texts = list(data.docs), list(data.docs.values())
    bm25 = BM25Retriever()
    bm25.index(ids, texts)
    dense = DenseRetriever("BAAI/bge-small-en-v1.5", device="cpu")
    dense.index(ids, texts)
    search_text = {q: data.search.get(q, t) for q, t in data.queries.items()}
    bm25_run, _ = search_all(bm25.search, search_text, 100)
    dense_run, _ = search_all(dense.search, search_text, 100)
    hybrid = {q: rrf([bm25_run[q], dense_run[q]], top_n=100) for q in data.queries}
    pool = {q: [d for d, _ in hybrid[q][: args.pool]] for q in data.queries}

    out = Path(f"results/{args.set}_{tag}_rerank")
    log = out / "answers.jsonl"
    answers = {**read_answers(Path(f"results/{args.set}_{tag}/llm_answers.jsonl"), args.model),
               **read_answers(log, args.model)}
    wanted = list(dict.fromkeys((q.rsplit(":", 1)[0], d) for q in pool for d in pool[q]))
    todo = [w for w in wanted if w not in answers]
    chars = sum(len(build_prompt(data.docs[d], data.claims[f"{c}:pro"], False)) for c, d in todo)
    print(f"{len(wanted)} statement-text pairs, {len(todo)} still to judge, "
          f"about {chars * 2 / 4 / 1e6:.2f}M input tokens")
    if args.dry_run:
        return

    if todo and not remote:
        out.mkdir(parents=True, exist_ok=True)
        (out / "pairs.json").write_text(json.dumps(todo))
        print("Now run:\nPYTHONPATH=src uv run --no-project --python 3.12 --with mlx-lm "
              f"python scripts/llm_judge.py --data cache/{args.set}.json --model {args.model} "
              f"--pairs {out / 'pairs.json'} --out {out}")
        return
    if todo:
        out.mkdir(parents=True, exist_ok=True)
        judge, t0 = DeepSeekJudge(args.model), time.perf_counter()

        def ask(pair: tuple[str, str]) -> dict:
            claim_id, doc = pair
            probs, mass = judge_text(judge, data.docs[doc], data.claims[f"{claim_id}:pro"])
            return {"model": args.model, "claim": claim_id, "doc": doc,
                    "probs": probs, "letter_mass": mass}

        with log.open("a") as f, ThreadPoolExecutor(8) as workers:
            for n, r in enumerate(workers.map(ask, todo), 1):
                answers[r["claim"], r["doc"]] = r["probs"]
                f.write(json.dumps(r) + "\n")
                f.flush()
                if n % 50 == 0:
                    print(f"{n}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)

    llm_run = {}
    for q in data.queries:
        claim_id, side = q.rsplit(":", 1)
        llm_run[q] = rank_by_stance(pool[q], side, {d: answers[claim_id, d] for d in pool[q]})
    minilm = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    rel_run, _ = rerank_all(minilm, hybrid, data.queries, data.docs, args.pool)
    runs = {"hybrid": hybrid, f"hybrid + {label}": llm_run,
            f"hybrid + rerank + {label}": {q: rrf([rel_run[q], llm_run[q]]) for q in data.queries}}

    rows, margins = [], {}
    for name, run in runs.items():
        run_ids = ids_only(run)
        rows.append({"config": name, "ndcg@10": evaluate(run_ids, data.qrels, ks_recall=(10,))["ndcg@10"],
                     **stance_breakdown(run_ids, data.qrels, data.wrong_side)})
        margins[name] = per_claim_breakdown(
            run_ids, data.queries, data.qrels, data.wrong_side, metric="side_margin")
    m = pd.DataFrame(margins)
    for nli, folder in (("nli small", args.set), ("nli large", f"{args.set}_nli_large")):
        saved = Path(f"results/{folder}/stance_margin_per_claim.csv")
        if saved.exists():
            m[nli] = pd.read_csv(saved, index_col=0)[HYBRID_NLI]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).round(4)
    df.to_csv(out / "results.csv", index=False)
    m.to_csv(out / "margin_per_claim.csv")
    print("\n" + df.to_string(index=False))
    print("\nSide margin@10 by statement (hybrid search):\n" + m.round(3).to_string())
    print("\nAverage margin, and p against 0 (sign-flip over statements):")
    for name in m:
        print(f"  {name:28s} {m[name].mean():+.3f}  p={sign_flip_p(m[name]):.3f}")
    for name in ("nli small", "nli large"):
        if name in m:
            diff = (m[f"hybrid + {label}"] - m[name]).round(6)
            print(f"  {label} - {name}: {diff.mean():+.3f}, better on {(diff > 0).sum()}, "
                  f"worse on {(diff < 0).sum()} of {len(diff)}, p={sign_flip_p(diff):.3f}")


if __name__ == "__main__":
    main()
