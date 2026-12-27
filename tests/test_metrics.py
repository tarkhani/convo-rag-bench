"""Retrieval and answer metrics."""
import pytest

from ragzoo.metrics import is_abstain, retrieval_metrics, token_f1
from ragzoo.schema import Unit


def test_f1():
    assert token_f1("7 May 2023", "7 May 2023") == 1.0 and token_f1("nothing", "7 May") == 0.0


def test_f1_keeps_and():
    assert token_f1("running and pottery", "running, pottery") < 1.0


def test_ndcg_is_fair_across_chunkings():
    U = lambda i, turns: Unit(f"u{i}", "x", "w " * 5, turns, "S1", [])
    gold = ["t1", "t2", "t3"]
    small = [U(i, [t]) for i, t in enumerate(gold + ["t4", "t5"])]          # one turn per unit
    big = [U(0, gold + ["t4"]), U(1, ["t5"])]                               # one unit holds all gold
    assert retrieval_metrics(small, gold, ["S1"], 10, all_units=small)["ndcg@10"] == 1.0
    assert retrieval_metrics(big, gold, ["S1"], 10, all_units=big)["ndcg@10"] == 1.0
    worse = small[3:] + small[:3]
    assert retrieval_metrics(worse, gold, ["S1"], 10, all_units=small)["ndcg@10"] < 1.0
    assert "session_recall@10" not in retrieval_metrics(small, gold, ["S1"], 10, multi_session=False)


@pytest.mark.parametrize("pred, abst", [
    ("I don't know.", True), ("Unknown", True), ("Not mentioned in the conversation.", True),
    ("The excerpts provide no information about that.", True),
    ("The cause of the fire was unknown to the neighbours, but Ana said it started in the kitchen.", False),
    ("Lisbon", False),
])
def test_abstain_detection(pred, abst):
    assert is_abstain(pred) is abst
