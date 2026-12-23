"""Build a stance-aware clause retrieval test set from ContractNLI (Koreeda & Manning, 2021).

ContractNLI labels 607 NDAs against 17 fixed hypotheses. For each contract and hypothesis it says
Entailment, Contradiction, or NotMentioned, and lists the clauses ("spans") that prove it.

Here the clauses of every contract in a split are pooled into one corpus. Each hypothesis becomes
two queries, one for clauses that support it and one for clauses that contradict it. The result is
the same StanceDataset used for args.me, so run_stance_eval.py and stance_auroc.py work unchanged.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from rerank_bench.argsme import StanceDataset

SIDES = {"Entailment": "pro", "Contradiction": "con"}
SPLITS = ("train", "dev", "test")


def load_split(zip_path: str | Path, split: str) -> dict:
    """Read one split straight from the official zip (nothing is extracted to disk)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    with zipfile.ZipFile(zip_path) as z:
        return json.loads(z.read(f"contract-nli/{split}.json"))


def build_contractnli_dataset(
    raw: dict, min_per_side: int = 5, min_words: int = 4
) -> StanceDataset:
    """raw: a parsed ContractNLI split.

    min_words drops headings and numbering ("5.", "NOW THEREFORE"), whether or not they are
    labelled as evidence. Hypotheses with fewer than min_per_side clauses on either side are left
    out, because they cannot show whether a system tells the sides apart.
    """
    docs: dict[str, str] = {}
    evidence: dict[str, dict[str, set[str]]] = {
        h: {"pro": set(), "con": set()} for h in raw["labels"]
    }
    for contract in raw["documents"]:
        kept = {}
        for i, (start, end) in enumerate(contract["spans"]):
            text = " ".join(contract["text"][start:end].split())
            if len(text.split()) >= min_words:
                kept[i] = f"{contract['id']}:{i}"
                docs[kept[i]] = text
        for h, ann in contract["annotation_sets"][0]["annotations"].items():
            side = SIDES.get(ann["choice"])  # None for NotMentioned
            if side:
                evidence[h][side].update(kept[i] for i in ann["spans"] if i in kept)

    ds = StanceDataset(docs=docs, queries={}, qrels={})
    for h, sides in evidence.items():
        if min(len(sides["pro"]), len(sides["con"])) < min_per_side:
            continue
        hypothesis = raw["labels"][h]["hypothesis"]
        for side, other, verb in (("pro", "con", "supporting"), ("con", "pro", "contradicting")):
            qid = f"{h}:{side}"
            ds.queries[qid] = f"Contract clauses {verb} this statement: {hypothesis}"
            ds.qrels[qid] = {d: 1 for d in sorted(sides[side])}
            ds.wrong_side[qid] = set(sides[other])
            ds.claims[qid] = hypothesis
    if not ds.queries:
        raise ValueError(f"No hypothesis had at least {min_per_side} clauses on both sides.")
    return ds
