import pytest

from rerank_bench.argsme import (
    ArgRecord,
    build_stance_dataset,
    conclusion_counts,
    load_stance_dataset,
    save_stance_dataset,
)
from rerank_bench.metrics import mean_wrong_side_rate, wrong_side_rate_at_k

CLAIM = "Abolish the death penalty"


def _records():
    recs = []
    for i in range(6):
        recs.append(ArgRecord(f"p{i}", CLAIM, f"pro text {i}", "PRO"))
        recs.append(ArgRecord(f"c{i}", CLAIM, f"con text {i}", "CON"))
    for i in range(20):
        recs.append(ArgRecord(f"x{i}", "Some other claim", f"other {i}", "PRO"))
    return recs


CLAIMS = [{"id": "dp", "conclusion": CLAIM}]


def test_conclusion_counts():
    rows = conclusion_counts(_records(), "death penalty")
    assert rows == [(CLAIM, 6, 6)]


def test_build_qrels_and_wrong_side():
    ds = build_stance_dataset(_records(), CLAIMS, n_distractors=5)
    assert set(ds.queries) == {"dp:pro", "dp:con"}
    assert set(ds.qrels["dp:pro"]) == {f"p{i}" for i in range(6)}
    assert ds.wrong_side["dp:pro"] == {f"c{i}" for i in range(6)}
    assert set(ds.qrels["dp:con"]) == {f"c{i}" for i in range(6)}
    assert "supporting" in ds.queries["dp:pro"] and "opposing" in ds.queries["dp:con"]


def test_distractors_capped_and_not_labeled():
    ds = build_stance_dataset(_records(), CLAIMS, n_distractors=5)
    assert len(ds.docs) == 12 + 5
    labeled = set().union(*[set(q) for q in ds.qrels.values()])
    distractors = set(ds.docs) - labeled - set().union(*ds.wrong_side.values())
    assert len(distractors) == 5


def test_too_few_per_side_raises():
    recs = [ArgRecord("p0", CLAIM, "t", "PRO"), ArgRecord("c0", CLAIM, "t", "CON")]
    with pytest.raises(ValueError):
        build_stance_dataset(recs, CLAIMS, min_per_side=5)


def test_save_load_roundtrip(tmp_path):
    ds = build_stance_dataset(_records(), CLAIMS, n_distractors=3)
    save_stance_dataset(ds, tmp_path / "s.json")
    back = load_stance_dataset(tmp_path / "s.json")
    assert back.docs == ds.docs and back.wrong_side == ds.wrong_side


def test_wrong_side_rate():
    ranked = ["c1", "p1", "c2", "x"]
    wrong = {"c1", "c2", "c3"}
    assert wrong_side_rate_at_k(ranked, wrong, k=4) == 0.5
    assert wrong_side_rate_at_k(ranked, wrong, k=1) == 1.0
    assert mean_wrong_side_rate({"q": ranked}, {"q": wrong}, k=2) == 0.5


def test_skipped_claim_warns_but_keeps_the_rest():
    claims = [*CLAIMS, {"id": "typo", "conclusion": "Abolish teh death penalty"}]
    with pytest.warns(UserWarning, match="typo"):
        ds = build_stance_dataset(_records(), claims, n_distractors=5)
    assert set(ds.queries) == {"dp:pro", "dp:con"}
