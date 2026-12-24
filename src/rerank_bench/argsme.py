"""Build a stance-aware retrieval test set from the args.me corpus.

In args.me every argument has a conclusion (a claim, often the debate title)
and premises with a stance, PRO or CON, *relative to that conclusion*.

Because stance is relative to the conclusion, we only trust it when many
arguments share the EXACT same conclusion string. Workflow:
  1. explore: find conclusions with plenty of PRO and CON arguments
  2. pick a few and list them in claims.json
  3. build: PRO/CON queries per claim, with hidden stance labels as the answer key
"""
from __future__ import annotations

import json
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from rerank_bench.data import Dataset


@dataclass
class ArgRecord:
    doc_id: str
    conclusion: str
    text: str
    stance: str  # "PRO" or "CON", relative to the conclusion


@dataclass
class StanceDataset(Dataset):
    # query_id -> doc ids that argue the OPPOSITE side of that query
    wrong_side: dict[str, set[str]] = field(default_factory=dict)
    # query_id -> the claim the query is about
    claims: dict[str, str] = field(default_factory=dict)
    # query_id -> shorter text for the first-stage search, where the full query would mislead it
    search: dict[str, str] = field(default_factory=dict)


def _norm_stance(raw) -> str | None:
    s = str(getattr(raw, "name", raw)).upper().split(".")[-1]
    return s if s in ("PRO", "CON") else None


def iter_argsme(name: str = "argsme/2020-04-01", limit: int | None = None) -> Iterator[ArgRecord]:
    """Stream args.me via ir_datasets as simple ArgRecords (skips docs without a clear stance)."""
    import ir_datasets

    ds = ir_datasets.load(name)
    for i, d in enumerate(ds.docs_iter()):
        if limit is not None and i >= limit:
            break
        premises = getattr(d, "premises", None) or []
        if not premises:
            continue
        stance = _norm_stance(getattr(premises[0], "stance", None))
        conclusion = (getattr(d, "conclusion", "") or "").strip()
        text = " ".join(p.text for p in premises if getattr(p, "text", None)).strip()
        if stance is None or not conclusion or not text:
            continue
        yield ArgRecord(d.doc_id, conclusion, text, stance)


def conclusion_counts(
    records: Iterable[ArgRecord], keyword: str, top: int = 30
) -> list[tuple[str, int, int]]:
    """Conclusions containing `keyword`, as (conclusion, n_pro, n_con), most common first."""
    kw = keyword.lower()
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"PRO": 0, "CON": 0})
    for r in records:
        if kw in r.conclusion.lower():
            counts[r.conclusion][r.stance] += 1
    rows = [(c, v["PRO"], v["CON"]) for c, v in counts.items()]
    rows.sort(key=lambda x: -(x[1] + x[2]))
    return rows[:top]


def build_stance_dataset(
    records: Iterable[ArgRecord],
    claims: list[dict],
    n_distractors: int = 2000,
    min_per_side: int = 5,
    include_conclusion: bool = True,
    seed: int = 0,
) -> StanceDataset:
    """claims: [{"id": "death_penalty", "conclusion": "<exact conclusion string>"}, ...]

    Each claim yields two queries ("supporting" and "opposing"). A doc is relevant
    to a query only if it has that claim's exact conclusion AND the matching stance.
    Docs with the same conclusion but the other stance are tracked as wrong_side.
    Distractors are random other arguments, picked with reservoir sampling so the
    corpus is only streamed once.
    """
    by_conclusion = {c["conclusion"]: c["id"] for c in claims}
    by_claim: dict[str, dict[str, list[str]]] = {
        c["id"]: {"PRO": [], "CON": []} for c in claims
    }
    matched: dict[str, ArgRecord] = {}
    reservoir: list[ArgRecord] = []
    rng = random.Random(seed)
    seen = 0

    for r in records:
        cid = by_conclusion.get(r.conclusion)
        if cid is not None:
            matched[r.doc_id] = r
            by_claim[cid][r.stance].append(r.doc_id)
        elif n_distractors > 0:
            seen += 1
            if len(reservoir) < n_distractors:
                reservoir.append(r)
            else:
                j = rng.randrange(seen)
                if j < n_distractors:
                    reservoir[j] = r

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    wrong_side: dict[str, set[str]] = {}
    claim_of: dict[str, str] = {}
    skipped = []

    for c in claims:
        sides = by_claim[c["id"]]
        if len(sides["PRO"]) < min_per_side or len(sides["CON"]) < min_per_side:
            skipped.append((c["id"], len(sides["PRO"]), len(sides["CON"])))
            continue
        for side, other, verb in (("PRO", "CON", "supporting"), ("CON", "PRO", "opposing")):
            qid = f"{c['id']}:{side.lower()}"
            queries[qid] = f"Arguments {verb} this claim: {c['conclusion']}"
            qrels[qid] = {d: 1 for d in sides[side]}
            wrong_side[qid] = set(sides[other])
            claim_of[qid] = c["conclusion"]

    if not queries:
        raise ValueError(
            f"No claim had at least {min_per_side} PRO and CON arguments "
            f"(id, n_pro, n_con): {skipped}. Check the exact conclusion strings."
        )

    if skipped:
        warnings.warn(
            f"Skipped claims with fewer than {min_per_side} PRO or CON arguments "
            f"(id, n_pro, n_con): {skipped}. Check the exact conclusion strings.",
            stacklevel=2,
        )

    docs: dict[str, str] = {}
    for r in list(matched.values()) + reservoir:
        docs[r.doc_id] = f"{r.conclusion}. {r.text}" if include_conclusion else r.text

    return StanceDataset(
        docs=docs, queries=queries, qrels=qrels, wrong_side=wrong_side, claims=claim_of
    )


def save_stance_dataset(ds: StanceDataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "docs": ds.docs,
        "queries": ds.queries,
        "qrels": ds.qrels,
        "wrong_side": {q: sorted(v) for q, v in ds.wrong_side.items()},
        "claims": ds.claims,
    }
    if ds.search:
        payload["search"] = ds.search
    path.write_text(json.dumps(payload))


def load_stance_dataset(path: str | Path) -> StanceDataset:
    p = json.loads(Path(path).read_text())
    return StanceDataset(
        docs=p["docs"],
        queries=p["queries"],
        qrels=p["qrels"],
        wrong_side={q: set(v) for q, v in p["wrong_side"].items()},
        claims=p["claims"],
        search=p.get("search", {}),
    )
