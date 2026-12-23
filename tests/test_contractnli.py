import pytest

from rerank_bench.contractnli import build_contractnli_dataset

CLAUSES = [
    "5.",
    "Recipient may keep one\n archival copy.",
    "Recipient must destroy all copies.",
    "This is governed by Ohio law.",
]


def _contract(cid, choice, spans):
    text, offsets = "", []
    for c in CLAUSES:
        offsets.append([len(text), len(text) + len(c)])
        text += c + "\n"
    ann = {
        "h1": {"choice": choice, "spans": spans},
        "h2": {"choice": "NotMentioned", "spans": []},
    }
    return {"id": cid, "text": text, "spans": offsets, "annotation_sets": [{"annotations": ann}]}


RAW = {
    "documents": [_contract(1, "Entailment", [0, 1]), _contract(2, "Contradiction", [2])],
    "labels": {"h1": {"hypothesis": "May retain copies."}, "h2": {"hypothesis": "Unused."}},
}


def test_labels_map_to_the_right_side_and_contract():
    ds = build_contractnli_dataset(RAW, min_per_side=1)
    assert set(ds.queries) == {"h1:pro", "h1:con"}  # h2 has no evidence, so it is left out
    assert ds.qrels["h1:pro"] == {"1:1": 1}
    assert ds.qrels["h1:con"] == {"2:2": 1}
    assert ds.wrong_side["h1:pro"] == {"2:2"} and ds.wrong_side["h1:con"] == {"1:1"}
    assert ds.claims["h1:con"] == "May retain copies."


def test_short_clauses_dropped_and_whitespace_cleaned():
    ds = build_contractnli_dataset(RAW, min_per_side=1)
    assert len(ds.docs) == 6 and "1:0" not in ds.docs
    assert ds.docs["1:1"] == "Recipient may keep one archival copy."


def test_one_sided_data_raises():
    with pytest.raises(ValueError):
        build_contractnli_dataset(RAW, min_per_side=2)
