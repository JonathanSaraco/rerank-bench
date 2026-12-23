import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).parents[1] / "scripts" / "run_stance_eval.py"
_spec = importlib.util.spec_from_file_location("run_stance_eval", _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

PRO, CON = {"p1", "p2", "p3"}, {"c1"}
QRELS = {"h:pro": dict.fromkeys(PRO, 1), "h:con": dict.fromkeys(CON, 1)}
WRONG = {"h:pro": CON, "h:con": PRO}


def test_margin_is_zero_when_both_sides_get_the_same_ranking():
    same = ["p1", "p2", "x", "c1", "p3"]  # lopsided corpus, stance-blind system
    out = _mod.stance_breakdown({"h:pro": same, "h:con": same}, QRELS, WRONG, k=5)
    assert out["side_margin"] == pytest.approx(0)


def test_margin_counts_queries_with_no_on_claim_results():
    run = {"h:pro": ["p1", "x"], "h:con": ["x", "y"]}
    out = _mod.stance_breakdown(run, QRELS, WRONG, k=2)
    assert out["side_margin"] == pytest.approx(0.25)  # mean of 0.5 and 0
    assert out["right_side_share"] == 1.0  # the empty query is skipped
