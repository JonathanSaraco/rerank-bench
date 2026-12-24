"""Build bullish/bearish retrieval test sets from financial news headlines.

forex:   headlines hand-labelled for their likely short-term effect on one currency pair
         (Fatouros and Kouroumali, 2023).
SEntFiN: headlines hand-labelled separately for each company, index, commodity, or currency
         they mention (Sinha et al., 2022), so one headline can be good for one and bad for another.

"pro" is bullish and "con" is bearish. Neutral headlines stay in the corpus but are on neither side.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from rerank_bench.argsme import StanceDataset

SIDES = {"positive": "pro", "negative": "con"}

# Words that give the direction away on their own. Fixed before any system was scored.
_DIRECTION = re.compile(
    r"\b(?:"
    r"ris(?:e|es|ing|en)|rose|f[ae]ll(?:s|ing|en)?|gain(?:s|ed|ing|ers?)?|los(?:e|es|t|ing|ers?|s|ses)"
    r"|drop(?:s|ped|ping)?|declin(?:e|es|ed|ing)|advanc(?:e|es|ed|ing)|retreat(?:s|ed|ing)?"
    r"|surg(?:e|es|ed|ing)|jump(?:s|ed|ing)?|soar(?:s|ed|ing)?|rall(?:y|ies|ied|ying)"
    r"|climb(?:s|ed|ing)?|slip(?:s|ped|ping)?|slid(?:e|es|ing)?|slump(?:s|ed|ing)?"
    r"|plung(?:e|es|ed|ing)|tumbl(?:e|es|ed|ing)|s[aiu]nk(?:s|ing)?|crash(?:es|ed|ing)?"
    r"|tank(?:s|ed|ing)?|dip(?:s|ped|ping)?|eas(?:e|es|ed|ing)|edg(?:e|es|ed|ing)|sheds?|shedding"
    r"|rebound(?:s|ed|ing)?|recover(?:s|ed|ing|y)?|bounc(?:e|es|ed|ing)|pullbacks?|sell-?offs?"
    r"|up|down|upside|downside|upwards?|downwards?|uptrend|downtrend|above|below"
    r"|high(?:s|er|est)?|low(?:s|er|est)?|strong(?:er|est)?|weak(?:er|est|ness)?|strength"
    r"|strengthen(?:s|ed|ing)?|weaken(?:s|ed|ing)?|firm(?:s|er|ed)?|soft(?:er|ens?|ened)?"
    r"|positive|negative|bull(?:s|ish)?|bear(?:s|ish)?|buy(?:s|ing)?|sell(?:s|ing)?|bought|sold"
    r")\b",
    re.IGNORECASE,
)


def states_direction(headline: str) -> bool:
    """True if a word such as "rises" or "bearish" gives the direction away."""
    return bool(_DIRECTION.search(headline))


def parse_decisions(raw: str) -> dict[str, str]:
    """Read SEntFiN's {'Gold': 'negative', ...}, including names with a stray apostrophe."""
    found = re.findall(r"""['"](.+?)['"]\s*:\s*['"](positive|negative|neutral)['"]""", raw)
    if not found:
        raise ValueError(f"No entity labels in {raw!r}")
    return {name.strip().lower(): label for name, label in found}


def _add_claim(ds: StanceDataset, c: dict, found: dict[str, list[str]]) -> None:
    claim = c["claim"]
    for side, other, verb in (("pro", "con", "supporting"), ("con", "pro", "opposing")):
        qid = f"{c['id']}:{side}"
        ds.queries[qid] = f"News {verb} this claim: {claim}"
        ds.qrels[qid] = {d: 1 for d in found[side]}
        ds.wrong_side[qid] = set(found[other])
        ds.claims[qid] = claim
        if "search" in c:
            ds.search[qid] = c["search"]


def _build(
    labels: dict[str, tuple[str, dict[str, set[str]]]], claims: Iterable[dict],
    min_per_side: int, no_direction_words: bool,
) -> StanceDataset:
    """labels: doc id -> (headline, {claim id: labels given to it}). Mixed labels fit neither side."""
    kept = {d: v for d, v in labels.items() if not (no_direction_words and states_direction(v[0]))}
    ds = StanceDataset(docs={d: text for d, (text, _) in kept.items()}, queries={}, qrels={})
    for c in claims:
        found: dict[str, list[str]] = {"pro": [], "con": []}
        for doc_id, (_, by_claim) in kept.items():
            given = by_claim.get(c["id"], set())
            if len(given) == 1 and (side := SIDES.get(next(iter(given)))):
                found[side].append(doc_id)
        if min(len(found["pro"]), len(found["con"])) >= min_per_side:
            _add_claim(ds, c, found)
    return ds


def build_forex_dataset(
    rows: Iterable[dict], claims: list[dict], min_per_side: int = 5, no_direction_words: bool = False,
) -> StanceDataset:
    """Headlines only: the labels were given to headlines, not to the article text."""
    by_ticker = {c["ticker"]: c["id"] for c in claims}
    ids: dict[str, str] = {}
    labels: dict[str, tuple[str, dict[str, set[str]]]] = {}
    for i, r in enumerate(rows):
        text = " ".join(r["title"].split())
        doc_id = ids.setdefault(text.lower(), f"fx:{i}")
        by_claim = labels.setdefault(doc_id, (text, {}))[1]
        by_claim.setdefault(by_ticker[r["ticker"]], set()).add(r["true_sentiment"].lower())
    return _build(labels, claims, min_per_side, no_direction_words)


def build_sentfin_dataset(
    rows: Iterable[dict], entities: list[dict], split: str,
    min_per_side: int = 5, no_direction_words: bool = False,
) -> StanceDataset:
    """Every headline is in the corpus; only entities in `split` (dev or eval) become claims."""
    claim_of = {name: e["id"] for e in entities for name in e["names"]}
    ids: dict[str, str] = {}
    labels: dict[str, tuple[str, dict[str, set[str]]]] = {}
    for r in rows:
        text = " ".join(r["Title"].split())
        doc_id = ids.setdefault(text.lower(), f"sf:{r['S No.']}")
        by_claim = labels.setdefault(doc_id, (text, {}))[1]
        for name, label in parse_decisions(r["Decisions"]).items():
            if name in claim_of:
                by_claim.setdefault(claim_of[name], set()).add(label)
    return _build(labels, [e for e in entities if e["split"] == split],
                  min_per_side, no_direction_words)


def mixed_headlines(rows: Iterable[dict]) -> set[str]:
    """Headlines (lowercased) that are good news for one named thing and bad news for another."""
    return {
        " ".join(r["Title"].split()).lower() for r in rows
        if {"positive", "negative"} <= set(parse_decisions(r["Decisions"]).values())
    }
