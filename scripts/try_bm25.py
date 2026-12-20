from rerank_bench.data import load_beir
from rerank_bench.bm25 import BM25Retriever
from rerank_bench.metrics import evaluate

data = load_beir()  # full SciFact
ids, texts = list(data.docs), list(data.docs.values())

bm25 = BM25Retriever()
bm25.index(ids, texts)

run = {qid: [d for d, _ in bm25.search(q, k=100)] for qid, q in data.queries.items()}
print(evaluate(run, data.qrels))