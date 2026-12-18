import time

import numpy as np
import pandas as pd
import pytest

from src import np_rule
from src.np_rule import NOWHERE, NP, PUBCHEM_ONLY, Marker, PubchemIndex, apply_np_rule, np_keys_from, rerank

PHENOL, CRESOL, HEXANE, HEPTANE = "Oc1ccccc1", "Cc1ccccc1O", "CCCCCC", "CCCCCCC"
ENOL, KETONE = "CC(O)=C", "CC(C)=O"


def keys_of(smiles):
    return np_rule.raw_key(smiles), np_rule.canonical_key(smiles)


def build_index(tmp_path, smiles_list):
    rows = sorted((np_rule.exact_mass(s), np_rule.raw_key(s)) for s in smiles_list)
    rows = [(50.0, "AAAAAAAAAAAAAA")] + rows + [(900.0, "ZZZZZZZZZZZZZZ")]
    np.save(tmp_path / "mass.npy", np.array([m for m, _ in rows], dtype=np.float64))
    np.save(tmp_path / "ik14.npy", np.array([k.encode() for _, k in rows], dtype="S14"))
    return PubchemIndex(tmp_path)


def test_the_tautomer_canonical_key_joins_two_notations_of_one_structure():
    assert np_rule.raw_key(ENOL) != np_rule.raw_key(KETONE)
    assert np_rule.canonical_key(ENOL) == np_rule.canonical_key(KETONE)
    assert np_rule.canonical_key("not a smiles") is None and np_rule.raw_key("not a smiles") is None


def test_the_three_marks_and_their_order_of_precedence(tmp_path):
    index = build_index(tmp_path, [PHENOL, CRESOL])
    np_keys = {np_rule.raw_key(CRESOL)}
    marker = Marker(np_keys, index, v21_pubchem={HEPTANE})
    assert marker.mark(CRESOL) == NP
    assert marker.mark(PHENOL) == PUBCHEM_ONLY
    assert marker.mark(HEPTANE) == PUBCHEM_ONLY
    assert marker.mark(HEXANE) == NOWHERE and marker.mark("not a smiles") == NOWHERE


def test_a_structure_in_coconut_and_in_pubchem_is_np(tmp_path):
    marker = Marker({np_rule.raw_key(PHENOL)}, build_index(tmp_path, [PHENOL]))
    assert marker.mark(PHENOL) == NP


def test_np_membership_is_found_through_the_canonical_key():
    marker = Marker({np_rule.canonical_key(KETONE)})
    assert marker.mark(ENOL) == NP


def test_the_pubchem_index_looks_only_inside_the_mass_window(tmp_path):
    index = build_index(tmp_path, [PHENOL])
    mass = np_rule.exact_mass(PHENOL)
    assert index.contains(mass, [np_rule.raw_key(PHENOL)])
    assert index.contains(mass * (1 + 9e-6), [np_rule.raw_key(PHENOL)])
    assert not index.contains(mass * (1 + 20e-6), [np_rule.raw_key(PHENOL)])
    assert not index.contains(mass, [np_rule.raw_key(CRESOL)]) and not index.contains(mass, [None])


def test_without_an_index_a_non_np_structure_is_nowhere_unless_in_the_version_21_tier():
    assert Marker(set()).mark(PHENOL) == NOWHERE
    assert Marker(set(), v21_pubchem={PHENOL}).mark(PHENOL) == PUBCHEM_ONLY


def test_a_forced_key_is_nowhere_whatever_the_tables_say():
    marker = Marker({np_rule.raw_key(PHENOL)}, v21_pubchem={PHENOL})
    raw, canon = keys_of(PHENOL)
    assert marker.mark(PHENOL) == NP and marker.mark(PHENOL, forced_nowhere=raw) == NOWHERE
    assert marker.mark(PHENOL, forced_nowhere=canon) == NOWHERE and marker.mark(PHENOL, forced_nowhere="OTHERKEY") == NP


def test_prefilled_caches_are_used_without_rdkit_work():
    key_cache = {"s": dict(raw="RAWKEY", canon="CANONKEY")}
    marker = Marker({"CANONKEY"}, key_cache=key_cache, pubchem_cache={"p": True})
    assert marker.mark("s") == NP and marker.mark("p") == PUBCHEM_ONLY


def test_rerank_moves_pubchem_only_to_the_end_and_keeps_every_group_in_order():
    candidates = ["p1", "n1", "w1", "p2", "n2"]
    marks = [PUBCHEM_ONLY, NP, NOWHERE, PUBCHEM_ONLY, NP]
    assert rerank(candidates, marks, keep_rank1=False) == ["n1", "w1", "n2", "p1", "p2"]
    assert rerank(candidates, marks, keep_rank1=True) == ["p1", "n1", "w1", "n2", "p2"]
    assert rerank(["a", "b"], [NP, NOWHERE], False) == ["a", "b"] and rerank([], [], True) == []


@pytest.fixture
def marker():
    marks = dict(p1=PUBCHEM_ONLY, p2=PUBCHEM_ONLY, n1=NP, w1=NOWHERE)
    key_cache = {s: dict(raw=s, canon=s) for s in marks}
    return Marker({"n1"}, key_cache=key_cache, pubchem_cache={"p1": True, "p2": True, "n1": True, "w1": False})


LISTS = {"a": ["p1", "p2", "n1", "w1"], "b": ["p1", "n1", "w1", "p2"], "c": ["w1", "n1"], "u": ["p1", "n1"]}
LIB = {"a": 0.95, "b": 0.3, "c": 0.0}


def test_the_rule_keeps_the_first_candidate_only_when_the_library_score_is_high(marker):
    new, stats, details = apply_np_rule(LISTS, LIB, marker, always_keep_rank1=False)
    assert new["a"] == ["p1", "n1", "w1", "p2"] and new["b"] == ["n1", "w1", "p1", "p2"]
    assert new["c"] == LISTS["c"] and new["u"] == LISTS["u"]
    assert (stats["molecules"], stats["lists_changed"], stats["rank1_changed"], stats["rank1_kept"]) == (3, 2, 1, 1)
    assert stats["candidates"] == {NP: 3, PUBCHEM_ONLY: 4, NOWHERE: 3} and stats["rank1"] == {NP: 0, PUBCHEM_ONLY: 2, NOWHERE: 1}
    assert [d["molecule_id"] for d in details] == ["a", "b"] and details[1]["rank1_changed"] and not details[0]["rank1_changed"]


def test_the_safe_variant_never_changes_a_first_candidate(marker):
    new, stats, _ = apply_np_rule(LISTS, LIB, marker, always_keep_rank1=True)
    assert new["b"] == ["p1", "n1", "w1", "p2"] and new["a"] == ["p1", "n1", "w1", "p2"]
    assert (stats["lists_changed"], stats["rank1_changed"], stats["rank1_kept"]) == (1, 0, 3)


def test_molecules_without_a_library_score_are_left_alone_and_not_counted(marker):
    new, stats, _ = apply_np_rule(LISTS, {}, marker, always_keep_rank1=False)
    assert new == LISTS and stats["molecules"] == 0 and sum(stats["candidates"].values()) == 0


def test_the_input_lists_are_not_modified(marker):
    before = {k: list(v) for k, v in LISTS.items()}
    apply_np_rule(LISTS, LIB, marker, always_keep_rank1=False)
    assert LISTS == before


def test_a_forced_truth_key_changes_its_mark_inside_the_rule(marker):
    new, _, _ = apply_np_rule({"a": ["w1", "p1", "n1"]}, {"a": 0.0}, marker, False, forced_nowhere={"a": "p1"})
    assert new["a"] == ["w1", "p1", "n1"]


def test_an_exceeded_budget_raises(marker):
    with pytest.raises(TimeoutError):
        apply_np_rule(LISTS, LIB, marker, False, deadline=time.time() - 1)


def test_np_keys_come_from_coconut_and_from_np_training_sources_only(tmp_path):
    pd.DataFrame(dict(inchikey14=["COCO", "NOTCOCO"], in_coconut=[True, False])).to_parquet(tmp_path / "pool.parquet")
    pd.DataFrame(dict(ingest_lib=["enveda-np-examples", "gnps", "enveda-np-examples"], inchikey14=["TRAINNP", "TRAINOTHER", "COCO"])).to_parquet(tmp_path / "train.parquet")
    assert np_keys_from(tmp_path / "pool.parquet", tmp_path / "train.parquet") == {"COCO", "TRAINNP"}
    assert np_keys_from(tmp_path / "pool.parquet", tmp_path / "train.parquet", extra=[{"EXTRA"}]) == {"COCO", "TRAINNP", "EXTRA"}


def test_soft_only_bars_a_pubchem_only_first_candidate_and_keeps_the_rest_in_order():
    marks = [PUBCHEM_ONLY, PUBCHEM_ONLY, NP, PUBCHEM_ONLY, NOWHERE]
    candidates = ["p1", "p2", "n1", "p3", "w1"]
    assert rerank(candidates, marks, keep_rank1=False, soft=True) == ["n1", "p1", "p2", "p3", "w1"]
    assert rerank(["p1", "n1", "p2"], [PUBCHEM_ONLY, NP, PUBCHEM_ONLY], False, soft=True) == ["n1", "p1", "p2"]
    assert rerank(candidates, marks, keep_rank1=True, soft=True) == candidates
    assert rerank(["n1", "p1", "w1"], [NP, PUBCHEM_ONLY, NOWHERE], False, soft=True) == ["n1", "p1", "w1"]
    assert rerank(["p1", "p2"], [PUBCHEM_ONLY, PUBCHEM_ONLY], False, soft=True) == ["p1", "p2"]


def test_soft_in_the_rule_keeps_the_library_protection_of_rank_1(marker):
    new, stats, _ = apply_np_rule(LISTS, LIB, marker, always_keep_rank1=False, soft=True)
    assert new["a"] == LISTS["a"] and new["b"] == ["n1", "p1", "w1", "p2"] and new["c"] == LISTS["c"]
    assert (stats["lists_changed"], stats["rank1_changed"]) == (1, 1)


def test_lotus_keys_add_a_natural_product_source(tmp_path):
    pd.DataFrame(dict(ik14=["LOTUSKEY111111", "LOTUSKEY222222"], scorer_key=["SCORERKEY11111", None])).to_parquet(tmp_path / "natural_products.parquet")
    pd.DataFrame(dict(inchikey14=["COCO"], in_coconut=[True])).to_parquet(tmp_path / "pool.parquet")
    pd.DataFrame(dict(ingest_lib=["gnps"], inchikey14=["OTHER"])).to_parquet(tmp_path / "train.parquet")
    assert np_rule.lotus_keys_from(tmp_path / "natural_products.parquet") == {"LOTUSKEY111111", "LOTUSKEY222222", "SCORERKEY11111"}
    keys = np_keys_from(tmp_path / "pool.parquet", tmp_path / "train.parquet", lotus_path=tmp_path / "natural_products.parquet")
    assert keys == {"COCO", "LOTUSKEY111111", "LOTUSKEY222222", "SCORERKEY11111"}
    assert np_keys_from(tmp_path / "pool.parquet", tmp_path / "train.parquet") == {"COCO"}
    assert Marker(keys, key_cache={"s": dict(raw="X", canon="SCORERKEY11111")}).mark("s") == NP
