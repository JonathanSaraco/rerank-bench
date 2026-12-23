"""Build a stance test set from IBM-ArgQ-Rank-30kArgs (Gretz et al., 2020).

30,497 short arguments on 71 debate topics, each judged for stance and quality by 10 people.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from rerank_bench.argsme import StanceDataset

SIDES = {"1": "pro", "-1": "con"}

# Words that give a verdict in any topic, and the verdict words the topics themselves use.
_MODAL = re.compile(r"\b(should|shouldn|shouldnt|must|mustn|ought|need to|needs to)\b", re.IGNORECASE)
_VERDICTS = (
    r"bans?|banned|banning", r"abolish\w*|abolition", r"abandon\w*", r"(?:il)?legal\w*",
    r"subsid\w*", r"prohibit\w*", r"adopt\w*", r"introduc\w*", r"limit\w*",
    r"ends?|ended|ending", r"stop\w*", r"cancel\w*", r"clos(?:e|es|ed|ing|ure)", r"fight\w*",
    r"oppos\w*", r"crim\w*|offen[cs]e", r"compulsory|mandatory", r"harm\w*|good",
)


def restates_claim(argument: str, topic: str) -> bool:
    """True if the argument states a verdict ("we should not ban X") instead of only reasons."""
    if _MODAL.search(argument):
        return True
    return any(
        re.search(rf"\b(?:{v})\b", topic, re.IGNORECASE) and re.search(rf"\b(?:{v})\b", argument, re.IGNORECASE)
        for v in _VERDICTS
    )


def build_ibm_dataset(
    rows: Iterable[dict], topics_from: set[str],
    min_stance_confidence: float = 0.9, min_quality: float = 0.7,
    reasons_only: bool = False,
) -> StanceDataset:
    """rows: csv rows, whose "set" column is train, dev, or test (each topic is in only one).

    Every argument passing the two thresholds goes into the corpus. Queries are made only for
    topics in the `topics_from` sets, so dev topics can be kept apart from reported ones.
    Arguments below the thresholds are left out, not treated as off-topic. reasons_only also
    leaves out arguments that restate the claim, whose side can be read off a single "not".
    """
    docs: dict[str, str] = {}
    seen: set[str] = set()
    sides: dict[str, dict[str, list[str]]] = {}
    for i, r in enumerate(rows):
        text = " ".join(r["argument"].split())
        side = SIDES.get(r["stance_WA"])
        if (side is None or text.lower() in seen
                or float(r["stance_WA_conf"]) < min_stance_confidence
                or float(r["WA"]) < min_quality
                or (reasons_only and restates_claim(text, r["topic"]))):
            continue
        seen.add(text.lower())
        docs[f"ibm:{i}"] = text
        if r["set"] in topics_from:
            sides.setdefault(r["topic"], {"pro": [], "con": []})[side].append(f"ibm:{i}")

    ds = StanceDataset(docs=docs, queries={}, qrels={})
    for topic, found in sorted(sides.items()):
        slug = re.sub(r"\W+", "_", topic.lower()).strip("_")
        for side, other, verb in (("pro", "con", "supporting"), ("con", "pro", "opposing")):
            qid = f"{slug}:{side}"
            ds.queries[qid] = f"Arguments {verb} this claim: {topic}"
            ds.qrels[qid] = {d: 1 for d in found[side]}
            ds.wrong_side[qid] = set(found[other])
            ds.claims[qid] = topic
    return ds
