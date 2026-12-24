import json
from pathlib import Path

import pytest

from rerank_bench.argsme import load_stance_dataset, save_stance_dataset
from rerank_bench.finance import (
    build_forex_dataset,
    build_sentfin_dataset,
    mixed_headlines,
    parse_decisions,
    states_direction,
)

GOLD = {"id": "gold", "split": "eval", "claim": "Good for gold.", "names": ["gold", "gold futures"]}
RUPEE = {"id": "rupee", "split": "dev", "claim": "Good for the rupee.", "names": ["rupee"]}


def _sf(i, title, decisions):
    return {"S No.": str(i), "Title": title, "Decisions": decisions}


SF_ROWS = [
    _sf(1, "Gold shines, rupee wilts", "{'Gold': 'positive', 'rupee': 'negative'}"),
    _sf(2, "Gold falls", "{'Gold Futures': 'negative'}"),
    _sf(3, "Gold flat", "{'Gold': 'neutral'}"),
    _sf(4, "Gold puzzles", "{'Gold': 'positive', 'Gold futures': 'negative'}"),
    _sf(5, "GOLD  falls", "{'Gold': 'negative'}"),  # duplicate of 2
]


def test_sentfin_sides_aliases_and_splits():
    ds = build_sentfin_dataset(SF_ROWS, [GOLD, RUPEE], "eval", min_per_side=1)
    assert set(ds.queries) == {"gold:pro", "gold:con"}  # rupee is a dev claim
    assert set(ds.docs) == {"sf:1", "sf:2", "sf:3", "sf:4"}
    assert ds.qrels["gold:pro"] == {"sf:1": 1}  # 3 is neutral, 4 has mixed labels
    assert ds.qrels["gold:con"] == {"sf:2": 1}
    assert ds.wrong_side["gold:pro"] == {"sf:2"}


def test_min_per_side_and_direction_filter():
    assert not build_sentfin_dataset(SF_ROWS, [GOLD], "eval", min_per_side=2).queries
    hard = build_sentfin_dataset(SF_ROWS, [GOLD], "eval", min_per_side=0, no_direction_words=True)
    assert "sf:2" not in hard.docs and "sf:1" in hard.docs


def test_forex_conflicting_duplicates_are_on_neither_side():
    claims = [{"id": "fx", "ticker": "EURUSD", "claim": "EURUSD will rise."}]
    rows = [{"title": t, "ticker": "EURUSD", "true_sentiment": s} for t, s in (
        ("ECB hikes", "Positive"), ("ECB cuts", "Negative"), ("ECB meets", "Positive"),
        ("ecb  meets", "Negative"))]
    ds = build_forex_dataset(rows, claims, min_per_side=1)
    assert len(ds.docs) == 3
    assert [ds.docs[d] for d in ds.qrels["fx:pro"]] == ["ECB hikes"]
    assert [ds.docs[d] for d in ds.qrels["fx:con"]] == ["ECB cuts"]


def test_parse_decisions_handles_apostrophes():
    assert parse_decisions("{'Dr Reddy's': 'neutral', 'L&T': 'positive'}") == {
        "dr reddy's": "neutral", "l&t": "positive"}
    with pytest.raises(ValueError):
        parse_decisions("{}")


def test_search_text_is_optional_and_survives_saving(tmp_path):
    assert not build_sentfin_dataset(SF_ROWS, [GOLD], "eval", min_per_side=1).search
    ds = build_sentfin_dataset(SF_ROWS, [{**GOLD, "search": "gold"}], "eval", min_per_side=1)
    assert ds.search == {"gold:pro": "gold", "gold:con": "gold"}
    save_stance_dataset(ds, tmp_path / "d.json")
    assert load_stance_dataset(tmp_path / "d.json") == ds


def test_mixed_headlines():
    assert mixed_headlines(SF_ROWS) == {"gold shines, rupee wilts", "gold puzzles"}


@pytest.mark.parametrize("text,expected", [
    ("Rupee falls 10 paise", True), ("EURUSD fell", True), ("Bears in control", True),
    ("Support at 1.10", False), ("Hawkish ECB lifts expectations", False), ("Update on gold", False),
])
def test_states_direction(text, expected):
    assert states_direction(text) is expected


def test_claims_file_is_consistent():
    c = json.loads((Path(__file__).parents[1] / "finance_claims.json").read_text())
    items = c["forex"] + c["entities"]
    assert len({i["id"] for i in items}) == len({i["claim"] for i in items}) == len(items)
    names = [n for e in c["entities"] for n in e["names"]]
    assert len(names) == len(set(names))  # no name feeds two claims
    assert {e["split"] for e in c["entities"]} == {"dev", "eval"}
