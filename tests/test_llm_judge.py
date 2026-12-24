import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "llm_judge", Path(__file__).parents[1] / "scripts" / "llm_judge.py")
llm_judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm_judge)


def test_letters_from_logprobs_adds_variants_and_rescales():
    top = [{"token": t, "logprob": math.log(p)} for t, p in
           (("A", 0.5), (" A", 0.1), ("B", 0.2), ("The", 0.2))]
    probs, mass = llm_judge.letters_from_logprobs(top)
    assert probs == pytest.approx([0.75, 0.25, 0.0])
    assert mass == pytest.approx(0.8)
    with pytest.raises(ValueError):
        llm_judge.letters_from_logprobs([{"token": "The", "logprob": 0.0}])


def test_swapped_prompt_swaps_only_the_first_two_options():
    plain, swapped = (llm_judge.build_prompt("T", "S", s) for s in (False, True))
    assert f"A. {llm_judge.SUPPORTS}" in plain and f"B. {llm_judge.SUPPORTS}" in swapped
    assert f"A. {llm_judge.CONTRADICTS}" in swapped


def test_sample_is_capped_and_repeatable():
    docs = [str(i) for i in range(10)]
    data = {"queries": {"c:pro": "", "c:con": ""},
            "qrels": {"c:pro": dict.fromkeys(docs[:7], 1), "c:con": dict.fromkeys(docs[7:], 1)}}
    got = llm_judge.sample(data, 5, 0)
    assert got == llm_judge.sample(data, 5, 0)
    assert [side for _, side, _ in got] == ["pro"] * 5 + ["con"] * 3


def test_rank_by_stance_reverses_for_con(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from llm_rerank import rank_by_stance

    answers = {"neither": [[0, 0, 1], [0, 0, 1]], "against": [[0, 1, 0], [0, 0.8, 0.2]],
               "for": [[1, 0, 0], [0.6, 0, 0.4]]}
    assert [d for d, _ in rank_by_stance(list(answers), "pro", answers)] == ["for", "neither", "against"]
    assert [d for d, _ in rank_by_stance(list(answers), "con", answers)] == ["against", "neither", "for"]
