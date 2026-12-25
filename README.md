# rerank-bench

**When is a reranker worth its latency, and can one tell which side of an argument a document is on?**

Many search and RAG systems work in two stages: a fast *retriever* finds candidates, then a slower
*reranker* reads each candidate alongside the query and reorders them. This project measures that
second stage on scientific claims (SciFact) and financial questions (FiQA), then on six
stance-retrieval test sets built from debate arguments (args.me, IBM), contracts (ContractNLI, MAUD), and
financial news (SEntFiN, forex headlines). I built it with Claude; see [Who did what](#who-did-what).

## Findings

**The short version:** ask a search system for clauses that *support* a statement and it returns clauses from both sides,
because it matches topics, not positions. A standard reranker does not fix this. A model that is told the statement
and the side does, and for the fine wording of merger agreements it takes an LLM.

The table shows the average **side margin**: of the top 10 results, the right-side ones minus the wrong-side ones, divided
by 10. 0 means the system cannot tell the sides apart, and 1 is perfect. All rows rerank the same 50 hybrid search candidates.

| Test set | Statements | Standard reranker (MiniLM) | Small NLI | Qwen 9B (laptop) | DeepSeek (API) |
|---|---|---|---|---|---|
| Debates, reasons only | 64 | +0.002 | **+0.784** | not tested | not tested |
| Financial news (SEntFiN) | 71 | +0.015 | **+0.492** | not tested | not tested |
| NDA clauses | 7 | 0.000 | +0.243 | +0.379 | **+0.400** |
| Merger agreements | 14 | +0.014 | +0.154 | +0.521 | **+0.614** |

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
4. **On contracts NLI is unreliable.** It beat chance on NDA clauses. On merger agreements it worked
   for some statements and ranked the wrong side first for others. A larger NLI model did not reliably
   help.
5. **LLMs do much better on merger agreements.** Across 14 statements, DeepSeek V4 Pro had an average side
   margin of +0.61, against +0.21 for the larger NLI model (p = 0.0002). Qwen3.5-9B, a free model
   running on a laptop, scored +0.52 (p = 0.002), but took two to three minutes per search. On NDAs the
   LLMs' lead over NLI is not statistically clear.
6. **On financial news NLI keeps up with a specialist.** Asked for bullish or bearish headlines, NLI
   did about as well as FinBERT, a finance sentiment model. It can also tell *which* asset a headline
   is good for, which FinBERT cannot.

**What I would take from this in practice:**

- **If only relevance matters,** test whether the reranker helps before paying for it. A good dense retriever may not need one.
- **If the side matters,** give the reranker the statement and the side as separate inputs. A small NLI model is fast
  (about 2 seconds for 50 merger excerpts on a laptop) and worked well on debates and headlines.
- **If the answer turns on fine legal wording,** use an LLM, and check the search step too. A reranker cannot rank a clause
  that search never found.

## Who did what

This project was built with Claude, Anthropic's AI assistant, through Claude Code.

- **Me:** the idea of testing RAG retrieval and reranking on many kinds of stance, the choice of areas to
  test (including contracts and financial news), and the decisions on what to run and publish.
- **Claude:** finding datasets, drafting the merger and finance claims, writing much of the code, running and
  analysing experiments, searching the literature, and drafting this README.

I approved the merger and finance claims before they were scored. No lawyer or finance expert has reviewed
them. "We" below means the two of us.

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
two sides from an AUROC of 0.462 to 0.624 (0.5 is chance). We found this fix after seeing the failed
result, on claims that are also in the final test set.

### A larger test: 64 claims

Nine claims is a small sample, and args.me debaters label their own arguments. So we repeated the test
on [IBM's argument dataset](https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k),
where 10 people judged each argument's side. We kept arguments with at least 0.9 stance confidence and
0.7 quality, and reported the 64 topics outside its dev split. Models and settings were unchanged.

Results are given as side margin, defined under [Findings](#findings).

| System | All arguments (19,256) | Reasons only (10,585) |
|---|---|---|
| BM25 | +0.007 | -0.002 |
| Dense | +0.089 | +0.001 |
| Hybrid | +0.067 | -0.009 |
| Hybrid + MiniLM | +0.097 | +0.002 |
| Hybrid + NLI | **+0.990** | **+0.784** |
| Hybrid + MiniLM + NLI | +0.830 | +0.578 |

- **The first column is too easy.** Many arguments restate the claim ("we should *not* ban..."), so one
  word gives away the side. After seeing that near-perfect score, we added the second column, which
  drops arguments containing "should" and similar words, or the claim's own verdict word.
- **NLI still beats chance on 61 of 64 claims** in the harder version (p < 0.001).
- **Dense and MiniLM only looked slightly side-aware.** Without the wording cue, that disappeared.

## Does it hold for legal contracts?

In contract review, a clause that permits something and a clause that forbids it use nearly the same
words. We turned [ContractNLI](https://stanfordnlp.github.io/contract-nli/) into the same kind of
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
about merger agreements. Claude drafted statements for the seven questions whose answers truly
conflict, and the wording was fixed before scoring anything. All 1,967 excerpts of up to 350 words form the corpus.
This section and the next two cover those first seven statements;
[seven more](#does-it-hold-on-new-merger-statements) were added later.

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

### Is the NLI model just too small?

We repeated both contract tests with `nli-deberta-v3-large`, the large version of the same model, and
changed nothing else. Side margin, hybrid + NLI:

| | Small | Large |
|---|---|---|
| Intervening Events must arise after signing | +0.80 | +0.90 |
| Stockholders receive only cash | +0.45 | +0.50 |
| Knowledge includes what an inquiry would reveal | +0.40 | +0.10 |
| Ordinary course is an outright duty | +0.25 | +0.65 |
| The fee can be due even if the other deal never closes | -0.15 | -0.10 |
| Known events can count | -0.40 | 0.00 |
| Entitled to specific performance | -0.40 | -0.10 |
| **Merger average** | +0.136 | **+0.279** |
| **NDA average** | +0.243 | **+0.257** |

- **A larger NLI model is not enough.** The three statements the small model got backwards are still at or
  below zero. The large model is closer to guessing than to being wrong.
- **The evidence for a gain is weak.** The large model did better on 6 of 7 merger statements (p = 0.16),
  and its average is still not clearly above chance (p = 0.22). With dense search it is (+0.271, p = 0.03).
- **On NDAs, size made almost no difference.**

### Can an LLM do better?

We asked two LLMs whether each text supports a statement, contradicts it, or does neither: DeepSeek V4 Pro through
its API, and Qwen3.5-9B compressed to 4 bits on a MacBook Air. Both had step-by-step reasoning turned off. The score is
P(supports) - P(contradicts), averaged over two orders of the options.

**Judging labelled texts, with no search.** AUROC, where 0.5 is guessing and 1.0 is perfect:

| | Small NLI | Large NLI | Qwen 9B | DeepSeek |
|---|---|---|---|---|
| Entitled to specific performance | 0.31 | 0.48 | 0.96 | **0.99** |
| Known events can count | 0.51 | 0.59 | 0.95 | **0.98** |
| The fee can be due even if the other deal never closes | 0.58 | 0.66 | 0.93 | **0.98** |
| **Merger average (7 statements)** | 0.69 | 0.74 | 0.95 | **0.98** |
| **NDA average (7 statements)** | 0.72 | 0.73 | 0.78 | **0.79** |

**Reranking the same 50 hybrid candidates.** Side margin, with the p-value against 0. "Best possible" is what a perfect
judge would score with these candidates:

| | Small NLI | Large NLI | Qwen 9B | DeepSeek | Best possible |
|---|---|---|---|---|---|
| Merger agreements | +0.136 (0.48) | +0.279 (0.22) | +0.557 (0.02) | **+0.664 (0.02)** | +0.779 |
| NDA clauses | +0.243 (0.03) | +0.257 (0.03) | +0.379 (0.02) | **+0.400 (0.02)** | +0.543 |

- **The answers were in the text, and NLI was missing them.** The pass mark, set before the test, was an AUROC of at
  least 0.75 on the three statements NLI failed. Both LLMs passed on all three.
- **DeepSeek beats NLI as a reranker on merger agreements.** It did better than the large NLI model on 6 of 7 statements and tied on
  the other (p = 0.03). Its margins on the three hard statements were +0.80, +0.60, and +0.50.
- **Qwen met one of its two pass marks**, both set before the test:
  - *Beat large NLI on merger agreements with p below 0.05:* **missed.** It did better on 6 of 7 statements and worse
    on 1 (p = 0.08). With seven more statements the difference became clear; see the next section.
  - *Score at least +0.20 on each of the three hard statements:* **met, one only just.** It scored +0.80, +0.50, and
    +0.20. The last is the termination fee statement, where DeepSeek scored +0.50.
- **Qwen favoured the right side on every statement.** Its margin was above zero on all 14 (7 merger, 7 NDA), though as low as +0.15 on
  two NDA statements. Neither NLI model was above zero on all 14.
- **DeepSeek looks stronger than Qwen on merger agreements**, better on 5 statements and tied on 2 (p = 0.06). On NDAs
  they were close (p = 0.50).
- **LLMs are not better everywhere.** On what counts as knowledge, the small NLI model scored +0.40, DeepSeek +0.25, and
  Qwen +0.20.
- **The NDA gains are less certain** (against large NLI, p = 0.09 for DeepSeek and 0.17 for Qwen). Some labels look wrong: a clause saying information
  "means but is not limited to" technical matters is labelled as supporting "only technical information".
- **Adding MiniLM's ranking hurt here** (merger agreements fell to +0.464 with DeepSeek and +0.371 with Qwen), although it helped NLI on SEntFiN.
- **The LLMs may have seen this data.** Both datasets are public, so they could be in the models' training text.
- **This does not show why LLMs do better.** They differ from the NLI models in size, training, and instructions: the
  prompt tells them to watch for exceptions, conditions, and exact wording.

**Qwen is free but slow.** Approximate time to rerank 50 merger excerpts on the same MacBook Air. The NLI models ran on
its CPU and Qwen on its GPU, so this compares the setups as we ran them, not the models alone:

| Small NLI | Large NLI | Qwen 9B |
|---|---|---|
| 2 seconds | 20-25 seconds | 2-3 minutes |

NDA clauses are shorter and took Qwen a little over a minute. That could suit a careful document review, but not live
search. Qwen's times are estimated from its average time per text.

### Does it hold on new merger statements?

Seven statements were too few to settle whether Qwen beats large NLI, so we added seven more from MAUD. Claude drafted
them after checking samples of the excerpts, and I approved the wording. The wording and Qwen's pass marks were
fixed before any model scored them. The search, models, and prompt did not change. Side margin on the same 50 hybrid
candidates:

| New statement (shortened) | Small NLI | Large NLI | Qwen 9B | DeepSeek | Best possible |
|---|---|---|---|---|---|
| Asset offers must cover all or substantially all assets | +0.40 | +0.55 | +0.75 | +0.70 | +0.85 |
| Board can change its recommendation: "reasonably likely" is enough | +0.35 | 0.00 | +0.70 | +0.85 | +1.00 |
| Consent promise covers every restricted action | +0.15 | -0.05 | +0.50 | +0.75 | +0.85 |
| Fee is triggered only by the same rival proposal | +0.20 | +0.50 | +0.50 | +0.55 | +0.60 |
| Only a material breach stops the target ending the deal | +0.10 | -0.10 | +0.45 | +0.60 | +0.95 |
| A deal signed eleven months later can trigger the fee | 0.00 | +0.10 | +0.30 | +0.30 | +0.30 |
| Board can talk to a rival: "reasonably likely" is enough | 0.00 | +0.05 | +0.20 | +0.20 | +0.65 |
| **New seven, average** | +0.171 | +0.150 | +0.486 | **+0.564** | +0.743 |
| First seven, average | +0.136 | +0.279 | +0.557 | **+0.664** | +0.779 |
| **All 14, average** | +0.154 | +0.214 | +0.521 | **+0.614** | +0.761 |

**Qwen passed all three marks:**

| Mark | Result |
|---|---|
| New seven: average above 0, with p below 0.05 | +0.486, p = 0.02 |
| New seven: at least +0.20 on 5 or more | 7 of 7, one of them exactly +0.20 |
| All 14: beats large NLI, with p below 0.05 | better on 12, worse on 1, tied on 1, p = 0.002 |

- **The gain does not rest on the first seven**, whose results we had already seen. On the new seven alone, Qwen beat
  large NLI on 6 and tied on 1 (p = 0.03).
- **DeepSeek beat large NLI on 13 of 14 and tied on the other** (p = 0.0002). It had no pass mark for this run.
- **DeepSeek is a little better than Qwen**: +0.09 on average over all 14 (p = 0.008).
- **The larger NLI model did not reliably help.** It scored slightly below the small one on the new seven.
- **Search limits some scores.** For the eleven months statement, search found only 3 of the 10 contradicting excerpts, so
  both LLMs already have the best possible score.
- **Adding MiniLM hurt again.** On the new seven, DeepSeek fell to +0.443 and Qwen to +0.386.
- **The 14 statements are not fully independent.** Three ask about the same termination fee clauses, and two turn on
  the same "would" or "reasonably likely" wording, so the p-values are somewhat optimistic.

## Does it work for bullish and bearish news?

Someone researching a position may want only the news that supports it, or only the news against it.
We built two test sets from headlines labelled by people. Claude drafted the claims, and their wording
was fixed before scoring:

- **[SEntFiN](https://github.com/pyRis/SEntFiN)**: 10,686 headlines, labelled separately for each asset they
  mention. 71 claims, such as "The news is positive for gold."
- **[Forex news](https://zenodo.org/records/7976208)**: 2,265 headlines on five currency pairs. 5 claims, such
  as "EURUSD will rise: the euro will strengthen against the US dollar."

A harder version of each drops every headline with a word such as "rises", "weak", or "bullish". The rival
is [FinBERT](https://huggingface.co/ProsusAI/finbert), which rates a headline as positive or negative but
never sees the claim. Side margin, reranking 50 hybrid candidates:

| Test set | Claims | MiniLM | FinBERT | NLI | NLI - FinBERT |
|---|---|---|---|---|---|
| SEntFiN | 71 | +0.015 | +0.466 | **+0.492** | +0.026 (p = 0.12) |
| SEntFiN, no direction words | 17 | +0.006 | +0.274 | **+0.368** | +0.094 (p = 0.001) |
| Forex | 5 | +0.020 | +0.360 | **+0.530** | +0.170 (p = 0.13) |
| Forex, no direction words | 5 | -0.010 | +0.230 | **+0.290** | +0.060 (p = 0.63) |

- **On ordinary headlines, NLI and FinBERT are about level.** On SEntFiN, 91% and 93% of their on-topic
  results were on the right side, against 51% for MiniLM.
- **NLI's lead without direction words is tentative.** It drops to +0.038 (p = 0.19) once MiniLM's ranking is
  fused with both.
- **NLI knows which asset is meant.** Some headlines are good for one asset and bad for another. NLI scored
  the right asset higher in 55 of 65 such pairs (85%). FinBERT always ties, because it never sees the claim.
- **Combining relevance and stance scored best on SEntFiN**: nDCG@10 was 0.705 for MiniLM + NLI, 0.616 for NLI
  alone, and 0.438 for MiniLM alone.
- **Five currency pairs are too few to test.** Even 5 wins out of 5 would give p = 0.06.

**This is the second run.** In the first, the search step used the full query, such as "News supporting this
claim: The news is positive for gold", and BM25 matched "news" instead of "gold". We switched the search step to
the asset name, checked that on 10 held-out claims, and rescored. The rerankers' input did not change.

| First run, full query | MiniLM | FinBERT | NLI | NLI - FinBERT |
|---|---|---|---|---|
| SEntFiN | +0.030 | +0.329 | +0.370 | +0.042 (p = 0.03) |
| SEntFiN, no direction words | +0.015 | +0.247 | +0.350 | +0.103 (p < 0.001) |
| Forex | +0.100 | +0.180 | +0.390 | +0.210 (p = 0.19) |
| Forex, no direction words | +0.040 | +0.180 | +0.240 | +0.060 (p = 0.50) |

These tests find headlines that *express* a view on an asset. They do not predict prices.

## Does combining relevance and stance help?

MiniLM stays on topic but ignores sides. NLI finds the right side but drifts off topic. The obvious
idea is to combine them, so we tested weighted blends and rank fusion at three candidate depths on
ContractNLI's train and dev splits. The two splits preferred different setups, so we fixed the one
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
- The LLMs were tested only on contracts, with one prompt.
- The FiQA queries are the first 200 by ID, not a random sample.
- Several comparisons are reported without a multiple-testing correction.
- The args.me set is small. The 18 args.me queries come from nine claims, and each supporting/opposing pair
  mirrors the other, so they are not 18 independent tests.
- The contract sets are small (14 merger and 7 NDA statements), and some merger statements share excerpts or wording.
- Three of the new merger statements have only 10 or 11 excerpts on one side, which makes their scores less stable.
- The NDA test has only 7 statements, because the other 10 of ContractNLI's 17 have fewer than
  five clauses on one side. Dev and test use different contracts but mostly the same statements.
- Contract clauses are judged alone, though some only make sense next to their neighbours.
- args.me stance labels come from the source debates. Only four of the nine claims were spot-checked.
- The MAUD labels are from experts, but no lawyer has reviewed the statements, which Claude drafted.
- The "reasons only" and "no direction words" filters are word lists, so some giveaways remain.
- Some SEntFiN labels look wrong, and headlines labelled for a narrower name than the claim count as misses.
- The finance claims overlap. The Sensex and Nifty move together, so 71 claims are not 71 independent tests.
- Some finance claims have fewer than 10 headlines on a side, so a perfect side margin is below 1 (about 0.89
  on SEntFiN).
- Latency was measured on a MacBook Air (CPU, except for Qwen), and excludes indexing. A GPU would change the trade-off.

## Related work

That search ignores stance, and that NLI can help, were both known before this project.

- **Stance in retrieval.** [Zhao et al. (2024)](https://arxiv.org/abs/2405.02714) showed that retrievers
  have limited ability to tell supporting documents from opposing ones.
  [Sparacino et al. (2026)](https://arxiv.org/abs/2608.28283), the closest work to this, found that
  embedding models follow topic and ignore the requested stance, and that an off-the-shelf reranker
  barely helped. They improve this by fine-tuning the embedding model; we use an off-the-shelf NLI
  reranker instead.
- **Stance and NLI in ranking.** [Jo et al. (2021)](https://aclanthology.org/2021.findings-emnlp.264/)
  used NLI to retrieve counterevidence. [Reimer et al. (2023)](https://aclanthology.org/2023.argmining-1.5/)
  reranked by stance, and found that significant gains mostly need a very accurate stance detector. A
  [course project](https://github.com/grsx394/argument-retrieval-stance) reranks args.me with NLI to
  balance the two sides, where we ask for one side.
- **Negation and contradiction.** [NevIR](https://arxiv.org/abs/2305.07614) showed that most retrieval
  models handle negation no better than chance, with cross-encoders doing best.
  [SparseCL](https://arxiv.org/abs/2406.10746) trains embeddings to find contradicting documents.
- **Contracts.** [ACORD](https://arxiv.org/abs/2501.06582) tests contract clause retrieval by relevance,
  not by side. [CLASH](https://arxiv.org/abs/2611.36774) finds clauses that contradict each other, and
  also reports weak results from NLI.

What we did not find is a test of retrieving contract clauses for or against a given statement, or a
comparison of NLI reranking across debates, contracts, and financial news. This was a short search, not a full review, so
earlier work may exist.

## How it works

| Part | Implementation |
|---|---|
| Keyword search | BM25 (`rank-bm25`) |
| Dense search | `BAAI/bge-small-en-v1.5` embeddings, cached on disk |
| Hybrid search | Reciprocal rank fusion of the two |
| Reranking | Cross-encoders from `sentence-transformers` |
| Stance reranking | `cross-encoder/nli-deberta-v3-small`, ranked by P(entailment) - P(contradiction), reversed for opposing queries |
| LLM reranking | DeepSeek V4 Pro (API) or Qwen3.5-9B (local, 4-bit), ranked by P(supports) - P(contradicts), reversed for opposing queries |
| Sentiment reranking | `ProsusAI/finbert`, ranked by P(positive) - P(negative), reversed for bearish queries |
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

# Larger NLI model on contracts (repeat with cache/maud.json)
uv run python scripts/run_stance_eval.py --data cache/contractnli_test.json \
    --nli-model cross-encoder/nli-deberta-v3-large --out results/contractnli_test_nli_large

# LLM judge and reranker (set DEEPSEEK_API_KEY; the API is paid). Repeat with contractnli_test.
uv run python scripts/llm_judge.py --model deepseek-v4-pro --data cache/maud.json --out results/maud_deepseek
uv run python scripts/llm_rerank.py --set maud

# The same with a local model (Apple silicon only). llm_rerank.py prints a command that judges the
# remaining texts; run it, then run llm_rerank.py again for the scores. Repeat with contractnli_test.
PYTHONPATH=src uv run --no-project --python 3.12 --with mlx-lm \
    python scripts/llm_judge.py --data cache/maud.json --out results/maud_llm
uv run python scripts/llm_rerank.py --set maud --model mlx-community/Qwen3.5-9B-MLX-4bit

# The seven new merger statements: small and large NLI, then the LLMs as above with --set maud_new
uv run python scripts/run_stance_eval.py --data cache/maud_new.json --out results/maud_new
uv run python scripts/run_stance_eval.py --data cache/maud_new.json \
    --nli-model cross-encoder/nli-deberta-v3-large --out results/maud_new_nli_large
uv run python scripts/llm_rerank.py --set maud_new

# Financial news (see the script for the two downloads)
uv run python scripts/build_finance_data.py
for d in sentfin_eval sentfin_eval_no_direction forex forex_no_direction; do
    uv run python scripts/run_stance_eval.py --data cache/$d.json --finbert --out results/$d
    uv run python scripts/run_stance_eval.py --data cache/$d.json --finbert --full-query-search \
        --out results/${d}_fullquery
done
uv run python scripts/compare_finance.py
uv run python scripts/compare_finance.py --suffix _fullquery
```

## Next steps

- Have a lawyer review the 14 merger statements and a sample of the labels
- Vary the number of candidates reranked on SciFact and FiQA
- Test LLMs on debates and financial news
- Add central bank statements, labelled as favouring tighter or looser policy

## Data credit

The debate test set in `data/` is built from the [args.me corpus](https://zenodo.org/records/4139439) by Ajjour et al.,
released under CC BY 4.0. We kept a subset of its arguments and put each one's claim in front of its text. SciFact and
FiQA are used through [BEIR](https://github.com/beir-cellar/beir) and are not redistributed here.

ContractNLI is by Yuta Koreeda and Christopher D. Manning
([Findings of EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.164/)), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The build script regroups its clauses and
labels into retrieval queries, and drops clauses under four words.

MAUD is by Wang et al. ([EMNLP 2023](https://aclanthology.org/2023.emnlp-main.1019/)), released under
CC BY 4.0. IBM-ArgQ-Rank-30kArgs is by Gretz et al. ([paper](https://arxiv.org/abs/1911.11408)), listed
as CC BY 3.0 on Hugging Face and CC BY-SA 3.0 on IBM's site. Neither text is redistributed here.

SEntFiN is by Sinha et al. ([paper](https://arxiv.org/abs/2305.12257)), released under the MIT licence. The
forex headlines are by Fatouros and Kouroumali ([Zenodo](https://zenodo.org/records/7976208)), released under
CC BY 4.0. Neither text is redistributed here.

## Licence

The code is released under the [MIT licence](LICENSE). The debate text in `data/` stays under the args.me corpus's
CC BY 4.0 licence, and the other datasets keep their own licences, listed above.
