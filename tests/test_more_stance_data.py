import json
from pathlib import Path

import pytest

from rerank_bench.ibm_args import build_ibm_dataset, restates_claim
from rerank_bench.maud import build_maud_dataset


def _arg(text, topic="We should ban X", stance="1", conf="1.0", quality="0.9", split="train"):
    return {"argument": text, "topic": topic, "stance_WA": stance, "stance_WA_conf": conf,
            "WA": quality, "set": split}


def test_ibm_filters_and_sides():
    rows = [
        _arg("good pro"), _arg("good con", stance="-1"), _arg("GOOD  pro"),  # duplicate
        _arg("unsure", conf="0.6"), _arg("poor", quality="0.2"),
        _arg("dev topic", topic="We should ban Y", split="dev"),
    ]
    ds = build_ibm_dataset(rows, {"train"})
    assert sorted(ds.docs.values()) == ["dev topic", "good con", "good pro"]
    assert set(ds.queries) == {"we_should_ban_x:pro", "we_should_ban_x:con"}
    assert [ds.docs[d] for d in ds.qrels["we_should_ban_x:con"]] == ["good con"]
    assert ds.wrong_side["we_should_ban_x:pro"] == set(ds.qrels["we_should_ban_x:con"])


STATEMENTS = [{"id": "s", "question": "Q", "statement": "Only cash.",
               "pro": ["Cash"], "con": ["Stock", "Mixed"]}]


def _row(text, answer, question="Q", kind="main"):
    return {"data_type": kind, "text": text, "answer": answer, "question": question}


def test_maud_maps_answers_and_drops_unusable_rows():
    rows = [
        _row("pays cash", "Cash"), _row("pays  cash", "Cash"), _row("pays stock", "Stock"),
        _row("either", "Other"), _row("unrelated", "Yes", question="Other question"),
        _row("shortened", "Cash", kind="abridged"), _row("long " * 400, "Cash"),
        _row("disputed", "Cash"), _row("disputed", "Mixed"),
    ]
    ds = build_maud_dataset(rows, STATEMENTS)
    assert sorted(ds.docs.values()) == [
        "disputed", "either", "pays cash", "pays stock", "unrelated"]
    assert [ds.docs[d] for d in ds.qrels["s:pro"]] == ["pays cash"]  # disputed is on neither side
    assert [ds.docs[d] for d in ds.qrels["s:con"]] == ["pays stock"]


def test_maud_bad_answer_string_raises():
    with pytest.raises(ValueError):
        build_maud_dataset([_row("pays cash", "Cash")], STATEMENTS)


def test_maud_two_statements_can_share_a_question():
    other = {"id": "t", "question": "Q", "statement": "Some stock.", "pro": ["Stock"], "con": ["Cash"]}
    ds = build_maud_dataset([_row("pays cash", "Cash"), _row("pays stock", "Stock")], [*STATEMENTS, other])
    assert [ds.docs[d] for d in ds.qrels["s:pro"]] == ["pays cash"]
    assert [ds.docs[d] for d in ds.qrels["t:pro"]] == ["pays stock"]


def test_statement_files_are_consistent():
    root = Path(__file__).parents[1]
    files = [json.loads((root / f).read_text()) for f in ("maud_statements.json", "maud_statements_new.json")]
    items = [s for f in files for s in f]
    assert len({s["id"] for s in items}) == len(items) == 14
    assert all(len({s["question"] for s in f}) == len(f) for f in files)
    assert all(not set(s["pro"]) & set(s["con"]) for s in items)


def test_restates_claim():
    topic = "We should ban whaling"
    assert restates_claim("we should not ban whaling, it is tradition", topic)
    assert restates_claim("whaling was banned for good reason", topic)
    assert not restates_claim("whales are intelligent and feel pain", topic)
    assert not restates_claim("urban areas depend on it", topic)  # "ban" inside a word
    assert not restates_claim("a ban is not relevant here", "We should adopt atheism")
