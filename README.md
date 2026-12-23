# rerank-bench

**When is a reranker worth its latency, and can one tell which side of an argument a document is on?**

Many search and RAG systems work in two stages: a fast *retriever* finds candidates, then a slower
*reranker* reads each candidate alongside the query and reorders them. This project measures that
second stage on scientific claims (SciFact), financial questions (FiQA), and a stance-retrieval
test set I built from debate arguments (args.me).

## Findings

1. **Reranking helped only where the retriever was weak.** On FiQA, a MiniLM reranker raised BM25 by
   0.110 nDCG@10 and hybrid search by 0.051, but gave no detectable gain over dense retrieval, which
   was the best system overall. On SciFact it gave no detectable gain for any retriever. It added
   about one second per query on a laptop CPU.
2. **Topical relevance is not stance.** Asked for arguments *supporting* or *opposing* a claim,
   BM25, dense, hybrid, and MiniLM-reranked search all picked the correct side about half the time,
   which is chance.
3. **A model that is told the claim and the side does better.** Reranking with a natural language
   inference (NLI) model put 71-74% of on-claim results on the correct side, at the cost of more
   off-topic results.

## Does reranking help?

![Latency against nDCG@10 for each retriever, with and without reranking](docs/latency_vs_quality.png)

nDCG@10, reranking the top 50 candidates with `ms-marco-MiniLM-L-6-v2`. Brackets are 95% intervals
from a paired bootstrap over queries; **bold** means the interval excludes zero.

| Dataset | Retriever | Alone | + rerank | Change |
|---|---|---|---|---|
| SciFact | BM25 | 0.666 | 0.685 | +0.019 [-0.012, +0.050] |
| SciFact | Dense | 0.713 | 0.696 | -0.017 [-0.045, +0.011] |
| SciFact | Hybrid | 0.708 | 0.694 | -0.014 [-0.043, +0.015] |
| FiQA | BM25 | 0.255 | 0.365 | **+0.110 [+0.080, +0.140]** |
| FiQA | Dense | 0.495 | 0.472 | -0.023 [-0.054, +0.008] |
| FiQA | Hybrid | 0.405 | 0.456 | **+0.051 [+0.017, +0.087]** |

SciFact is the full test set (5,183 documents, 300 queries). FiQA is the full corpus (57,638
documents) with 200 test queries.

- **No detectable gain is not proof of harm.** Both dense intervals include zero.
- **The FiQA hybrid gain is less certain on MRR@10**, where the interval just includes zero
  (+0.044 [-0.007, +0.095]).
- **A larger reranker did not change the pattern.** In a smaller FiQA test (5,000 documents, 100
  queries), dense retrieval scored 0.714 alone, 0.651 with MiniLM, and 0.614 with
  `bge-reranker-base`, which was also about four times slower.

## Can search tell the two sides apart?

The test set has nine claims, such as "Homework should be banned". Each gives two queries, one
asking for supporting arguments and one for opposing arguments, over 2,739 documents.

- **Right side**: of the top-10 results about the claim, the share on the requested side. 0.5 is chance.
- **On claim**: the share of the top 10 that is about the claim at all.

| System | Right side | On claim | nDCG@10 |
|---|---|---|---|
| BM25 | 0.498 | 0.961 | 0.491 |
| Dense | 0.488 | 0.944 | 0.448 |
| Hybrid | 0.499 | 0.956 | 0.478 |
| BM25 + MiniLM | 0.483 | 0.967 | 0.480 |
| Dense + MiniLM | 0.499 | 0.967 | 0.496 |
| Hybrid + MiniLM | 0.483 | 0.967 | 0.482 |
| Dense + NLI | **0.736** | 0.822 | 0.622 |
| Hybrid + NLI | **0.708** | 0.850 | 0.630 |

**This is not a like-for-like contest.** The NLI model receives the claim and the requested side as
separate inputs, while the other systems see only a query string. The result shows that stance has
to be modelled explicitly, not that NLI is a better general-purpose reranker.

**The first NLI attempt failed.** It scored at chance because every document began with the claim
itself. On the first four claims, removing that prefix raised the model's ability to separate the
two sides from an AUROC of 0.462 to 0.624 (0.5 is chance). I found this fix after seeing the failed
result, on claims that are also in the final test set.

## Where it fails

**Reranking can undo a perfect result.** On FiQA, dense retrieval put the only relevant answer first
for "1 EIN doing business under multiple business names" (nDCG@10 of 1.00). Reranking lowered that
to 0.33. In the other direction, "Is is possible to take a mortgage using Bitcoin as collateral?"
rose from 0.32 to 1.00. Across all 200 queries, reranking dense results helped 62, hurt 59, and tied
on 79.

**NLI drifts off topic.** It scores agreement with the claim, not relevance to it. For arguments
*opposing* "Xbox 360 is better than PS3", its top results included posts about Roblox and
Super Smash Bros.

**Some "off-topic" results are really labelling gaps.** For the same query it also returned an
argument filed under "PS3 is better than XBox 360". The answer key only accepts the exact claim
wording, so that counted as a miss.

## Limitations

- One embedding model and mostly one reranker were tested, so the results may not carry over to others.
- The FiQA queries are the first 200 by ID, not a random sample.
- Several comparisons are reported without a multiple-testing correction.
- The stance set is small. Its 18 queries come from nine claims, and each supporting/opposing pair
  mirrors the other, so they are not 18 independent tests.
- Stance labels come from the source debates. I spot-checked four of the nine claims.
- Latency was measured on a MacBook Air CPU, and excludes indexing. A GPU would change the trade-off.

## How it works

| Part | Implementation |
|---|---|
| Keyword search | BM25 (`rank-bm25`) |
| Dense search | `BAAI/bge-small-en-v1.5` embeddings, cached on disk |
| Hybrid search | Reciprocal rank fusion of the two |
| Reranking | Cross-encoders from `sentence-transformers` |
| Stance reranking | `cross-encoder/nli-deberta-v3-small`, ranked by P(entailment) - P(contradiction), reversed for opposing queries |
| Hosted reranking | Cohere Rerank client with caching, throttling, and retries; **not benchmarked yet** |

Library code is in `src/rerank_bench/`, and the experiments are in `scripts/`.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Models and datasets download on first use.

```bash
uv sync
uv run pytest

# Quick check on a small subset
uv run python scripts/run_eval.py --max-queries 50 --max-docs 500 --out results/debug

# Full runs
uv run python scripts/run_eval.py --out results/scifact_full
uv run python scripts/run_eval.py --dataset beir/fiqa/test --max-queries 200 --out results/fiqa_full_minilm

# Significance tests and chart
uv run python scripts/compare_configs.py --dir results/scifact_full
uv run python scripts/compare_configs.py --dir results/fiqa_full_minilm
uv run python scripts/plot_latency.py \
    --run "SciFact=results/scifact_full" --run "FiQA=results/fiqa_full_minilm"

# Stance retrieval (the test set is included in data/)
uv run python scripts/run_stance_eval.py
uv run python scripts/stance_auroc.py
```

## Next steps

- Benchmark Cohere Rerank on the same candidates
- Vary the number of candidates reranked (20, 50, 100)
- Add more claims, and a legal stance dataset such as ContractNLI
