# rerank-bench

**When is a reranker worth its latency, and can one tell which side of an argument a document is on?**

Many search and RAG systems work in two stages: a fast *retriever* finds candidates, then a slower
*reranker* reads each candidate alongside the query and reorders them. This project measures that
second stage on scientific claims (SciFact) and financial questions (FiQA), then on four
stance-retrieval test sets I built from debate arguments (args.me, IBM) and contracts (ContractNLI, MAUD).

## Findings

1. **Reranking helped only where the retriever was weak.** On FiQA, a MiniLM reranker raised BM25 by
   0.110 nDCG@10 and hybrid search by 0.051, but gave no detectable gain over dense retrieval, which
   was the best system overall. On SciFact it gave no detectable gain for any retriever. It added
   about one second per query on a laptop CPU.
2. **Topical relevance is not stance.** Asked for arguments *supporting* or *opposing* a claim,
   BM25, dense, hybrid, and MiniLM-reranked search all picked the correct side about half the time,
   which is chance. Others have shown this before; see [Related work](#related-work).
3. **A model that is told the claim and the side does far better on debates.** Across 64 debate
   claims, reranking with a natural language inference (NLI) model put 92% of on-claim results on
   the correct side, even after removing arguments that simply restate the claim. Systems without
   NLI stayed at 50%.
4. **On contracts it helps, but not reliably.** NLI beat chance on NDA clauses. On merger agreements
   it worked for some statements and ranked the wrong side first for others.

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

### A larger test: 64 claims

Nine claims is a small sample, and args.me debaters label their own arguments. So I repeated the test
on [IBM's argument dataset](https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k),
where 10 people judged each argument's side. I kept arguments with at least 0.9 stance confidence and
0.7 quality, and reported the 64 topics outside its dev split. Models and settings were unchanged.

**Side margin** is (right-side results - wrong-side results) / 10 in the top 10. 0 means blind to the side.

| System | All arguments (19,256) | Reasons only (10,585) |
|---|---|---|
| BM25 | +0.007 | -0.002 |
| Dense | +0.089 | +0.001 |
| Hybrid | +0.067 | -0.009 |
| Hybrid + MiniLM | +0.097 | +0.002 |
| Hybrid + NLI | **+0.990** | **+0.784** |
| Hybrid + MiniLM + NLI | +0.830 | +0.578 |

- **The first column is too easy.** Many arguments restate the claim ("we should *not* ban..."), so one
  word gives away the side. After seeing that near-perfect score, I added the second column, which
  drops arguments containing "should" and similar words, or the claim's own verdict word.
- **NLI still beats chance on 61 of 64 claims** in the harder version (p < 0.001).
- **Dense and MiniLM only looked slightly side-aware.** Without the wording cue, that disappeared.

## Does it hold for legal contracts?

In contract review, a clause that permits something and a clause that forbids it use nearly the same
words. I turned [ContractNLI](https://stanfordnlp.github.io/contract-nli/) into the same kind of
test: pool the clauses of many NDAs, then ask for those that support, or contradict, a statement such
as "Receiving Party may create a copy of some Confidential Information in some circumstances."

All decisions were made on the 61-contract dev split. The table is the 123-contract test split
(7,167 clauses, 7 statements, 14 queries), scored with that setup unchanged.

- **On statement**: the share of the top 10 that is labelled evidence for or against the statement.

| System | Side margin | On statement | nDCG@10 |
|---|---|---|---|
| BM25 | 0.000 | 0.500 | 0.243 |
| Dense | -0.007 | 0.350 | 0.180 |
| Hybrid | +0.007 | 0.464 | 0.260 |
| BM25 + MiniLM | +0.014 | 0.543 | 0.304 |
| Dense + MiniLM | -0.007 | 0.521 | 0.280 |
| Hybrid + MiniLM | 0.000 | 0.571 | 0.309 |
| Dense + NLI | **+0.214** | 0.329 | 0.292 |
| Hybrid + NLI | **+0.243** | 0.457 | 0.376 |

- **Both NLI rows are above zero on 6 of 7 statements** (exact sign-flip test, p = 0.03). No other
  system differs detectably from zero.
- **The gain is modest.** Given only labelled clauses, the NLI model separates supporting from
  contradicting ones with an average AUROC of 0.72 (0.5 is chance). It was never trained on contracts.
- **Dense retrieval was the weakest retriever here**, after being the strongest on SciFact and FiQA.
- **A larger reranker was worse here too.** Reranking 200 hybrid candidates, `bge-reranker-base`
  scored 0.158 nDCG@10 against MiniLM's 0.321, and lower on all 7 statements. On dev, shortening the
  query to the bare statement helped both models slightly but did not close the gap.
- **Why a different measure from the debate table?** On dev, dense retrieval scored a misleading 0.64
  on "right side", because that measure skips queries with no on-topic results. Its side margin was 0.03.

### Merger agreements: a mixed result

[MAUD](https://huggingface.co/datasets/theatticusproject/maud) has expert answers to fixed questions
about merger agreements. I wrote statements for the seven questions whose answers truly conflict, and
fixed the wording before scoring anything. All 1,967 excerpts of up to 350 words form the corpus.

| Statement | Side margin, hybrid + NLI | AUROC |
|---|---|---|
| Intervening Events must arise after signing | +0.80 | 0.82 |
| Stockholders receive only cash | +0.45 | 0.87 |
| Knowledge includes what an inquiry would reveal | +0.40 | 0.91 |
| Ordinary course is an outright duty, not an efforts duty | +0.25 | 0.81 |
| The fee can be due even if the other deal never closes | -0.15 | 0.58 |
| Known events count if their consequences were unknown | -0.40 | 0.51 |
| Entitled to specific performance, not merely to seek it | -0.40 | 0.31 |
| **Average** | **+0.136** (p = 0.48) | |

**The average is not distinguishable from chance.** AUROC, which scores labelled excerpts without any
retrieval, shows the same split: NLI handles plain differences, and fails where the answer turns on an
exception or a single word such as "seek". Hybrid + MiniLM averaged +0.021.

## Does combining relevance and stance help?

MiniLM stays on topic but ignores sides. NLI finds the right side but drifts off topic. The obvious
idea is to combine them, so I tested weighted blends and rank fusion at three candidate depths on
ContractNLI's train and dev splits. The two splits preferred different setups, so I fixed the one
with the best average, equal-weight rank fusion over 200 candidates, before scoring it below.

| Hybrid search, then | Candidates | Contracts nDCG@10 | Contracts side margin | Debates nDCG@10 | Debates side margin |
|---|---|---|---|---|---|
| MiniLM | 200 | 0.321 | +0.007 | 0.483 | -0.022 |
| NLI | 50 | 0.376 | +0.243 | 0.630 | +0.350 |
| NLI | 200 | 0.359 | +0.257 | **0.344** | +0.261 |
| MiniLM + NLI | 200 | 0.370 | +0.236 | 0.658 | +0.378 |

- **Fusion did not detectably beat NLI over 50 candidates** on either test set (p = 0.89 and 0.38 on
  nDCG@10), and on contracts it took 4.4 s per query instead of 0.8 s.
- **What fusion adds is safety.** Given 200 debate candidates, NLI alone fell from 0.630 to 0.344 as
  only 39% of its top 10 stayed on the claim. Fusion kept 84% on the claim.
- **In practice:** use NLI alone on a short candidate list, and add a relevance score if the list is long.

## Where it fails

**Reranking can undo a perfect result.** On FiQA, dense retrieval put the only relevant answer first
for "1 EIN doing business under multiple business names" (nDCG@10 of 1.00). Reranking lowered that
to 0.33. In the other direction, "Is is possible to take a mortgage using Bitcoin as collateral?"
rose from 0.32 to 1.00. Across all 200 queries, reranking dense results helped 62, hurt 59, and tied
on 79.

**NLI drifts off topic.** It scores agreement with the claim, not relevance to it. For arguments
*opposing* "Xbox 360 is better than PS3", its top results included posts about Roblox and
Super Smash Bros.

**In contracts, NLI confuses neighbouring ideas.** Asked for clauses letting a party *keep
information* after its return or destruction, it ranked clauses saying that *obligations* continue
after return or destruction.

**Some "off-topic" results are really labelling gaps.** For the same query it also returned an
argument filed under "PS3 is better than XBox 360". The answer key only accepts the exact claim
wording, so that counted as a miss.

## Limitations

- One embedding model and mostly one reranker were tested, so the results may not carry over to others.
- The FiQA queries are the first 200 by ID, not a random sample.
- Several comparisons are reported without a multiple-testing correction.
- The args.me and contract sets are small. The 18 args.me queries come from nine claims, and each supporting/opposing pair
  mirrors the other, so they are not 18 independent tests.
- The contract test has only 7 statements, because the other 10 of ContractNLI's 17 have fewer than
  five clauses on one side. Dev and test use different contracts but mostly the same statements.
- Contract clauses are judged alone, though some only make sense next to their neighbours.
- args.me stance labels come from the source debates. I spot-checked four of the nine claims.
- The MAUD labels are from experts, but no lawyer has reviewed the statements I wrote for them.
- The "reasons only" filter is a word list, so some arguments that give away their side remain.
- Latency was measured on a MacBook Air CPU, and excludes indexing. A GPU would change the trade-off.

## Related work

That search ignores stance, and that NLI can help, were both known before this project.

- **Stance in retrieval.** [Zhao et al. (2024)](https://arxiv.org/abs/2405.02714) showed that retrievers
  have limited ability to tell supporting documents from opposing ones.
  [Sparacino et al. (2026)](https://arxiv.org/abs/2608.28283), the closest work to this, found that
  embedding models follow topic and ignore the requested stance, and that an off-the-shelf reranker
  barely helped. They improve this by fine-tuning the embedding model; I use an off-the-shelf NLI
  reranker instead.
- **Stance and NLI in ranking.** [Jo et al. (2021)](https://aclanthology.org/2021.findings-emnlp.264/)
  used NLI to retrieve counterevidence. [Reimer et al. (2023)](https://aclanthology.org/2023.argmining-1.5/)
  reranked by stance, and found that significant gains mostly need a very accurate stance detector. A
  [course project](https://github.com/grsx394/argument-retrieval-stance) reranks args.me with NLI to
  balance the two sides, where I ask for one side.
- **Negation and contradiction.** [NevIR](https://arxiv.org/abs/2305.07614) showed that most retrieval
  models handle negation no better than chance, with cross-encoders doing best.
  [SparseCL](https://arxiv.org/abs/2406.10746) trains embeddings to find contradicting documents.
- **Contracts.** [ACORD](https://arxiv.org/abs/2501.06582) tests contract clause retrieval by relevance,
  not by side. [CLASH](https://arxiv.org/abs/2611.36774) finds clauses that contradict each other, and
  also reports weak results from NLI.

What I did not find is a test of retrieving contract clauses for or against a given statement, or a
comparison of NLI reranking on debates and contracts. This was a short search, not a full review, so
earlier work may exist.

## How it works

| Part | Implementation |
|---|---|
| Keyword search | BM25 (`rank-bm25`) |
| Dense search | `BAAI/bge-small-en-v1.5` embeddings, cached on disk |
| Hybrid search | Reciprocal rank fusion of the two |
| Reranking | Cross-encoders from `sentence-transformers` |
| Stance reranking | `cross-encoder/nli-deberta-v3-small`, ranked by P(entailment) - P(contradiction), reversed for opposing queries |
| Hosted reranking | Cohere Rerank client with caching, throttling, and retries; not used in any result here |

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

# Contract clauses (downloads 62 MB; see the dataset page for its terms)
curl -L https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip \
    --create-dirs -o cache/contract-nli.zip
uv run python scripts/build_contractnli_data.py --split test
uv run python scripts/run_stance_eval.py --data cache/contractnli_test.json --out results/contractnli_test
uv run python scripts/stance_auroc.py --data cache/contractnli_test.json --out results/contractnli_test

# Larger debate set and merger agreements (see the script for the two downloads)
uv run python scripts/build_more_stance_data.py
uv run python scripts/run_stance_eval.py --data cache/ibm_eval.json --out results/ibm_eval
uv run python scripts/run_stance_eval.py --data cache/ibm_eval_reasons.json --out results/ibm_eval_reasons
uv run python scripts/run_stance_eval.py --data cache/maud.json --out results/maud
uv run python scripts/stance_auroc.py --data cache/maud.json --out results/maud

# Combining MiniLM and NLI: choose on train and dev (repeat with --pool 100 and 200), then score
uv run python scripts/build_contractnli_data.py --split train
uv run python scripts/build_contractnli_data.py --split dev
uv run python scripts/tune_blend.py --data cache/contractnli_train.json --pool 50
uv run python scripts/tune_blend.py --data cache/contractnli_dev.json --pool 50
uv run python scripts/run_stance_eval.py --data cache/contractnli_test.json --pool 200 --out results/contractnli_test_pool200
uv run python scripts/run_stance_eval.py --pool 200 --out results/argsme_pool200

# Larger reranker on contracts
uv run python scripts/run_stance_eval.py --data cache/contractnli_test.json --pool 200 \
    --rerank-model BAAI/bge-reranker-base --out results/contractnli_test_bge
```

## Next steps

- Vary the number of candidates reranked on SciFact and FiQA
- Have a lawyer review the MAUD statements, and try a stronger NLI model or an LLM judge on them

## Data credit

ContractNLI is by Yuta Koreeda and Christopher D. Manning
([Findings of EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.164/)), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The build script regroups its clauses and
labels into retrieval queries, and drops clauses under four words.

MAUD is by Wang et al. ([EMNLP 2023](https://aclanthology.org/2023.emnlp-main.1019/)), released under
CC BY 4.0. IBM-ArgQ-Rank-30kArgs is by Gretz et al. ([paper](https://arxiv.org/abs/1911.11408)), listed
as CC BY 3.0 on Hugging Face and CC BY-SA 3.0 on IBM's site. Neither text is redistributed here.
