"""Build a stance test set from MAUD (Wang et al., 2023): expert-labelled merger agreements.

MAUD asks fixed questions about merger agreement excerpts. It has no statements to support or
contradict, so maud_statements.json and maud_statements_new.json supply them and say which expert answers fall on
each side. The labels are the experts'; the statement wording is this project's. Only questions
whose answers truly conflict are used: many MAUD "No" answers just mean the excerpt is silent.
"""
from __future__ import annotations

from collections.abc import Iterable

from rerank_bench.argsme import StanceDataset


def build_maud_dataset(
    rows: Iterable[dict], statements: list[dict], max_words: int = 350
) -> StanceDataset:
    """rows: MAUD csv rows. Each distinct excerpt becomes one document.

    Excerpts over max_words are left out entirely, because the rerankers would cut them off,
    possibly before the wording that decides the answer.
    """
    ids: dict[str, str] = {}
    sides: dict[str, dict[str, set[str]]] = {s["id"]: {"pro": set(), "con": set()} for s in statements}
    by_question: dict[str, list[dict]] = {}
    for s in statements:
        by_question.setdefault(s["question"], []).append(s)
    for r in rows:
        if r["data_type"] != "main":  # the rest are shortened or synthetic copies
            continue
        text = " ".join(r["text"].split())
        if len(text.split()) > max_words:
            continue
        doc_id = ids.setdefault(text, f"maud:{len(ids)}")
        for s in by_question.get(r["question"], []):
            for side in ("pro", "con"):
                if r["answer"] in s[side]:
                    sides[s["id"]][side].add(doc_id)

    ds = StanceDataset(docs={i: t for t, i in ids.items()}, queries={}, qrels={})
    for s in statements:
        both = sides[s["id"]]["pro"] & sides[s["id"]]["con"]
        found = {side: sides[s["id"]][side] - both for side in ("pro", "con")}
        if not found["pro"] or not found["con"]:
            raise ValueError(f"{s['id']} has no excerpts on one side: check its answer strings.")
        for side, other, verb in (("pro", "con", "supporting"), ("con", "pro", "contradicting")):
            qid = f"{s['id']}:{side}"
            ds.queries[qid] = f"Contract clauses {verb} this statement: {s['statement']}"
            ds.qrels[qid] = {d: 1 for d in sorted(found[side])}
            ds.wrong_side[qid] = found[other]
            ds.claims[qid] = s["statement"]
    return ds
