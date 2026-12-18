import json

import numpy as np
import pandas as pd
import pytest

from src import v21_rerank as vr

PHENOL, CRESOL = "Oc1ccccc1", "Cc1ccccc1O"


class FakeLookup:
    def __init__(self, table):
        self.table = table

    def info(self, smiles):
        return self.table[smiles]


def info(mass, formula, pop=0.0, in_coconut=0):
    return dict(mass=mass, formula=formula, pop=pop, in_coconut=in_coconut)


def evidence_rows(mid, smiles, library_max=0.5, processed=True, **columns):
    n = len(smiles)
    frame = pd.DataFrame(dict(molecule_id=mid, smiles=smiles, baseline_rank=range(1, n + 1), processed=processed, library_max=library_max,
                              proxy_gl=False, ice=np.nan, gl=np.nan, main_rank=0, prefusion_rank=0, engine2_rank=0, pubchem_rank=0))
    for name, values in columns.items():
        frame[name] = values
    return frame


def features_of(frame, lookup=None):
    lookup = lookup or FakeLookup({s: info(100.0, "C1") for s in frame.smiles})
    return vr.evidence_features(frame, lookup, {str(m): 100.0 for m in frame.molecule_id})


def test_rank_columns_become_one_over_three_plus_rank_and_zero_when_absent():
    assert vr.rrf_value([1, 2, 0]).tolist() == [0.25, 0.2, 0.0]


def test_z_scores_use_the_sample_deviation_and_zero_what_cannot_be_scored():
    z = vr.z_scores([1.0, 2.0, 3.0])
    assert z.tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert vr.z_scores([1.0, np.nan, 3.0]).tolist() == pytest.approx([-0.7071067811865475, 0.0, 0.7071067811865475])
    assert vr.z_scores([2.0, 2.0, 2.0]).tolist() == [0.0, 0.0, 0.0]
    assert vr.z_scores([5.0, np.nan, np.nan]).tolist() == [0.0, 0.0, 0.0]
    assert vr.z_scores([None, None]).tolist() == [0.0, 0.0]


def test_target_mass_is_the_median_over_spectra_and_handles_the_bare_anion():
    spectra = pd.DataFrame(dict(molecule_id=["a", "a", "a", "b", "c"], precursor_mz=[101.007276, 101.0, 101.007276, 200.0, 50.0],
                                adduct=["[M+H]+", "[M+H]+", "[M+H]+", "[M]-", "[unknown]"]))
    masses = vr.target_masses(spectra)
    assert masses["a"] == pytest.approx(100.0)
    assert masses["b"] == pytest.approx(200.00054858)
    assert np.isnan(masses["c"])


def test_features_of_a_molecule():
    frame = evidence_rows("m1", ["a", "b", "c"], main_rank=[2, 1, 0], pubchem_rank=[0, 0, 5], ice=[1.0, 2.0, 3.0], proxy_gl=[True, False, False])
    lookup = FakeLookup({"a": info(100.0, "C6H6O", 3.5, 1), "b": info(101.0, "C6H6O"), "c": info(99.0, "C5H5")})
    out = vr.evidence_features(frame, lookup, {"m1": 100.0})
    assert out.columns.tolist() == ["molecule_id", "smiles", "library_max"] + vr.ALL_FEATURES
    assert out["rrf_main_rank"].tolist() == [0.2, 0.25, 0.0]
    assert out["rrf_pubchem_rank"].tolist() == [0.0, 0.0, 0.125]
    assert out["z_ice"].tolist() == pytest.approx([-1.0, 0.0, 1.0]) and out["z_gl"].tolist() == [0.0, 0.0, 0.0]
    assert out["proxy_gl_float"].tolist() == [1.0, 0.0, 0.0]
    assert out["pop"].tolist() == [3.5, 0.0, 0.0] and out["in_coconut"].tolist() == [1, 0, 0]
    assert out["mass_error_ppm"].tolist() == pytest.approx([0.0, 1e6 / 101.0, 1e6 / 99.0])
    assert out["is_mode_formula"].tolist() == [1, 1, 0]


def test_the_mode_formula_of_a_tie_is_the_one_met_first_in_baseline_order():
    frame = evidence_rows("m1", ["b", "a"]).sort_values("baseline_rank", ascending=False)
    lookup = FakeLookup({"a": info(1.0, "CH4"), "b": info(1.0, "C2H6")})
    assert features_of(frame, lookup)["is_mode_formula"].tolist() == [1, 0]


def test_unprocessed_rows_are_left_alone():
    frame = pd.concat([evidence_rows("m1", ["a", "b"]), evidence_rows("m2", ["c", "d"], processed=False)], ignore_index=True)
    assert set(features_of(frame).molecule_id) == {"m1"}


def test_reorder_keeps_rank_1_at_the_library_tier_and_frees_it_below():
    scores = {"a": (0.1, 0), "b": (0.9, 1), "c": (0.5, 2)}
    assert vr.reorder(["a", "b", "c"], scores, 0.9) == (["a", "b", "c"], True)
    assert vr.reorder(["a", "b", "c"], scores, 0.89) == (["b", "c", "a"], False)


def test_reorder_puts_unscored_candidates_last_in_their_order_and_keeps_an_unscored_rank_1():
    scores = {"a": (0.1, 0), "b": (0.9, 1)}
    assert vr.reorder(["x", "a", "y", "b"], scores, 0.1) == (["x", "b", "a", "y"], True)
    assert vr.reorder(["a", "x", "b", "y"], scores, 0.1) == (["b", "a", "x", "y"], False)


def test_reorder_breaks_ties_by_baseline_rank():
    scores = {"a": (1.0, 5), "b": (1.0, 2), "c": (1.0, 9)}
    assert vr.reorder(["a", "b", "c"], scores, 0.0)[0] == ["b", "a", "c"]


def test_the_rrf_scorer_needs_every_weight_and_weighs_the_proxy_column_zero():
    weights = dict(w_base=1.0, w_main=2.0, w_pref=0.0, w_eng2=0.0, w_pc=0.0, w_ice=0.0, w_gl=0.0)
    with pytest.raises(ValueError):
        vr.RrfScorer({"w_base": 1.0})
    features = features_of(evidence_rows("m1", ["a", "b"], main_rank=[0, 1], proxy_gl=[True, True]))
    assert vr.RrfScorer(weights).score(features).tolist() == pytest.approx([1 / 4, 1 / 5 + 2 / 4])


def lists_and_features(library_max=0.5):
    frame = evidence_rows("m1", ["a", "b", "c", "d"], library_max=library_max, main_rank=[4, 1, 2, 3])
    return {"m1": ["a", "b", "c", "d"], "m2": ["p", "q"]}, features_of(frame)


def main_only():
    return vr.RrfScorer(dict(w_base=0.0, w_main=1.0, w_pref=0.0, w_eng2=0.0, w_pc=0.0, w_ice=0.0, w_gl=0.0))


def test_apply_rerank_reorders_the_evidence_lists_and_reports_what_changed():
    lists, features = lists_and_features()
    new, stats, details = vr.apply_rerank(lists, features, main_only())
    assert new == {"m1": ["b", "c", "d", "a"], "m2": ["p", "q"]}
    assert stats == dict(reranker="rrf", molecules=1, candidates_scored=4, lists_changed=1, rank1_changed=1, rank1_kept=0)
    assert details == [dict(molecule_id="m1", rank1_changed=True, rank1_kept=False, positions_changed=4, library_max=0.5)]
    assert lists["m1"] == ["a", "b", "c", "d"]


def test_apply_rerank_keeps_rank_1_for_a_library_hit():
    lists, features = lists_and_features(library_max=0.95)
    new, stats, _ = vr.apply_rerank(lists, features, main_only())
    assert new["m1"] == ["a", "b", "c", "d"][:1] + ["b", "c", "d"] and stats["rank1_kept"] == 1 and stats["rank1_changed"] == 0


def test_apply_rerank_ignores_candidates_outside_the_list_and_the_evidence():
    frame = evidence_rows("m1", ["a", "b", "c", "d"], main_rank=[4, 1, 2, 3])
    new, stats, _ = vr.apply_rerank({"m1": ["x", "d", "b"]}, features_of(frame), main_only())
    assert new["m1"] == ["x", "b", "d"] and stats["candidates_scored"] == 2


def test_apply_rerank_refuses_non_finite_scores():
    class Broken:
        kind = "broken"

        def score(self, features):
            return np.full(len(features), np.nan)

    lists, features = lists_and_features()
    with pytest.raises(ValueError):
        vr.apply_rerank(lists, features, Broken())


def test_apply_rerank_on_empty_evidence_changes_nothing():
    new, stats, details = vr.apply_rerank({"m1": ["a"]}, features_of(evidence_rows("m1", ["a"], processed=False)), main_only())
    assert new == {"m1": ["a"]} and stats["lists_changed"] == 0 and details == []


def test_the_popularity_index_adds_the_two_logs_and_keeps_the_best_key(tmp_path):
    keys = np.array([b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB", b"CCCCCCCCCCCCCC"], dtype="S14")
    np.save(tmp_path / "mass.npy", np.array([50.0, 100.0, 100.0000001]))
    np.save(tmp_path / "ik14.npy", keys)
    np.save(tmp_path / "lsid.npy", np.array([1.0, 2.0, 4.0], dtype=np.float16))
    np.save(tmp_path / "lpmid.npy", np.array([1.0, 0.5, 0.25], dtype=np.float16))
    index = vr.PopularityIndex(tmp_path)
    assert index.popularity(100.0, ["BBBBBBBBBBBBBB"]) == pytest.approx(2.5)
    assert index.popularity(100.0, [None, "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]) == pytest.approx(4.25)
    assert index.popularity(100.0, ["AAAAAAAAAAAAAA"]) == 0.0 and index.popularity(100.0, [None]) == 0.0


def test_the_candidate_lookup_reads_mass_formula_popularity_and_coconut(tmp_path):
    key = vr.raw_key(PHENOL)
    np.save(tmp_path / "mass.npy", np.array([vr.exact_mass(PHENOL)]))
    np.save(tmp_path / "ik14.npy", np.array([key.encode()], dtype="S14"))
    np.save(tmp_path / "lsid.npy", np.array([3.0], dtype=np.float16))
    np.save(tmp_path / "lpmid.npy", np.array([1.5], dtype=np.float16))
    lookup = vr.CandidateLookup(vr.PopularityIndex(tmp_path), {vr.raw_key(CRESOL)})
    phenol, cresol, broken = lookup.info(PHENOL), lookup.info(CRESOL), lookup.info("not a smiles")
    assert (phenol["formula"], phenol["pop"], phenol["in_coconut"]) == ("C6H6O", 4.5, 0)
    assert phenol["mass"] == pytest.approx(94.041865)
    assert (cresol["formula"], cresol["pop"], cresol["in_coconut"]) == ("C7H8O", 0.0, 1)
    assert np.isnan(broken["mass"]) and broken["formula"] == "" and broken["pop"] == 0.0 and broken["in_coconut"] == 0


def test_the_pool_flag_gives_the_coconut_keys(tmp_path):
    pd.DataFrame(dict(inchikey14=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", None], in_coconut=[True, False, True])).to_parquet(tmp_path / "pool.parquet")
    assert vr.coconut_keys_from(tmp_path / "pool.parquet") == {"AAAAAAAAAAAAAA"}


def test_load_scorer_reads_the_config_folder(tmp_path):
    (tmp_path / "final_rrf.json").write_text(json.dumps(dict(weights=dict(w_base=1, w_main=2, w_pref=3, w_eng2=4, w_pc=5, w_ice=6, w_gl=7))))
    assert vr.load_scorer(tmp_path, "rrf").vector.tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    (tmp_path / "final_rrf.json").write_text(json.dumps(dict(w_base=1, w_main=2, w_pref=3, w_eng2=4, w_pc=5, w_ice=6, w_gl=7)))
    assert vr.load_scorer(tmp_path, "rrf").vector.tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    with pytest.raises(ValueError):
        vr.load_scorer(tmp_path, "forest")


def test_the_lgbm_scorer_predicts_like_the_booster_and_checks_the_feature_names(tmp_path):
    lightgbm = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, len(vr.ALL_FEATURES)))
    y = (X[:, 1] > 0.5).astype(int)
    data = lightgbm.Dataset(X, label=y, group=[20] * 10, feature_name=vr.ALL_FEATURES)
    model = lightgbm.train(dict(objective="lambdarank", verbose=-1, seed=42, num_leaves=3), data, num_boost_round=5)
    model.save_model(str(tmp_path / "final_lgbm.txt"))
    (tmp_path / "final_lgbm_features.json").write_text(json.dumps(dict(features=vr.ALL_FEATURES)))
    scorer = vr.load_scorer(tmp_path, "lgbm")
    features = pd.DataFrame(X, columns=vr.ALL_FEATURES)
    assert scorer.score(features) == pytest.approx(model.predict(X))
    with pytest.raises(ValueError):
        vr.LgbmScorer(tmp_path / "final_lgbm.txt", vr.ALL_FEATURES[::-1])


def test_reorder_with_keep_rank1_always_keeps_rank_1():
    scores = {"a": (0.1, 0), "b": (0.9, 1), "c": (0.5, 2)}
    assert vr.reorder(["a", "b", "c"], scores, 0.5, keep_rank1=True) == (["a", "b", "c"], True)
    assert vr.reorder(["a", "b", "c"], scores, 0.0, keep_rank1=True) == (["a", "b", "c"], True)


def test_apply_rerank_with_keep_rank1_preserves_rank1():
    lists, features = lists_and_features(library_max=0.5)
    # Without keep_rank1, rank 1 moves:
    new_norm, stats_norm, _ = vr.apply_rerank(lists, features, main_only(), keep_rank1=False)
    assert stats_norm["rank1_changed"] == 1
    # With keep_rank1 passed directly:
    new_kept, stats_kept, _ = vr.apply_rerank(lists, features, main_only(), keep_rank1=True)
    assert new_kept["m1"][0] == lists["m1"][0]
    assert stats_kept["rank1_kept"] == 1
    assert stats_kept["rank1_changed"] == 0
    # With keep_rank1 stored on scorer:
    scorer_keep = vr.RrfScorer(dict(w_base=0.0, w_main=1.0, w_pref=0.0, w_eng2=0.0, w_pc=0.0, w_ice=0.0, w_gl=0.0), keep_rank1=True)
    new_sc, stats_sc, _ = vr.apply_rerank(lists, features, scorer_keep)
    assert new_sc["m1"][0] == lists["m1"][0]
    assert stats_sc["rank1_kept"] == 1
    assert stats_sc["rank1_changed"] == 0


def test_load_scorer_reads_keep_rank1(tmp_path):
    (tmp_path / "final_rrf.json").write_text(json.dumps(dict(w_base=1, w_main=2, w_pref=3, w_eng2=4, w_pc=5, w_ice=6, w_gl=7, keep_rank1=True)))
    scorer = vr.load_scorer(tmp_path, "rrf")
    assert scorer.keep_rank1 is True
