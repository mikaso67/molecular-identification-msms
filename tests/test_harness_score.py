import pandas as pd
import pytest

from src import harness_score as hs

TRUTH = pd.DataFrame({"molecule_id": ["a", "b", "c"], "match_key": ["KA", "KB", "KC"], "np_example": [True, False, False]})


def key_of(smiles):
    return {"x": "KA", "y": "KB", "z": "KC", "w": "KW"}.get(smiles)


def test_reciprocal_rank_and_rank():
    assert hs.reciprocal_rank("K", ["A", "K", "B"]) == 0.5 and hs.rank_of("K", ["A", "K"]) == 2
    assert hs.reciprocal_rank("K", ["A"]) == 0.0 and hs.rank_of("K", []) == 0


def test_the_truth_beyond_rank_25_does_not_count():
    keys = ["A"] * 25 + ["K"]
    assert hs.reciprocal_rank("K", keys) == 0.0 and hs.rank_of("K", keys) == 0


def test_score_ranks_each_molecule_on_its_own_list():
    submission = pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["x;w", "w;y", "w;w"]})
    out = hs.score(submission, TRUTH, key_of)
    assert out["rank"].tolist() == [1, 2, 0] and out.rr.tolist() == [1.0, 0.5, 0.0]
    summary = hs.summarize(out)
    assert summary["mrr25"] == pytest.approx(0.5) and summary["top1"] == pytest.approx(1 / 3) and summary["top25"] == pytest.approx(2 / 3)
    assert summary["by_group"]["np_example"]["mrr25"] == 1.0 and summary["by_group"]["other_np"]["molecules"] == 2


def test_missing_molecule_scores_zero():
    out = hs.score(pd.DataFrame({"molecule_id": ["a"], "smiles": ["x"]}), TRUTH, key_of)
    assert out.rr.tolist() == [1.0, 0.0, 0.0]


def test_weighted_score_uses_the_class_weights():
    assert hs.weighted({"c1": 1.0, "c2": 0.5, "c3": 0.0}) == pytest.approx(0.1 + 0.225)


def test_leak_audit_counts_molecules_with_the_truth_in_a_channel():
    lists = {"engine2": {"a": ["x"], "b": ["w"]}, "pubchem": {}}
    out = hs.leak_audit(TRUTH, lists, key_of)
    assert out["engine2"]["molecules_with_truth"] == 1 and out["engine2"]["ids"] == ["a"] and out["pubchem"]["molecules_with_truth"] == 0


def test_score_uses_the_group_column_when_the_truth_has_one():
    truth = pd.DataFrame({"molecule_id": ["a", "b"], "match_key": ["K1", "K2"], "np_example": [False, False], "group": ["np", "pc"]})
    submission = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["K1;K3", "K3;K2"]})
    table = hs.score(submission, truth, lambda s: s)
    assert table.group.tolist() == ["np", "pc"]
    assert table.rr.tolist() == [1.0, 0.5]
