import numpy as np
import pytest

from src import dreams_analog as da

ETHANOL, PROPANOL, BUTANOL, BENZENE, TOLUENE, PHENOL = "CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1"


class FakeDreams:
    def preprocess_spectrum(self, mzs, intensities, precursor_mz):
        if len(mzs) == 0:
            raise ValueError("no peaks")
        return np.full((101, 2), float(precursor_mz), dtype=np.float32)

    def embed_preprocessed(self, model, batch):
        return np.repeat(batch[:, :1, 0], 1024, axis=1).astype(np.float32)


def test_empty_spectra_are_skipped_and_positions_are_kept():
    spectra = [([100.0], [1.0], 200.0), ([], [], 300.0), ([101.0], [1.0], 400.0)]
    batch, kept = da.preprocess_spectra(FakeDreams(), spectra)
    assert batch.shape == (2, 101, 2) and kept.tolist() == [0, 2]
    empty, none = da.preprocess_spectra(FakeDreams(), [([], [], 1.0)])
    assert empty.shape == (0, 101, 2) and len(none) == 0


def test_embedding_batches_follow_the_input_order():
    batch = np.stack([np.full((101, 2), v, dtype=np.float32) for v in (1.0, 2.0, 3.0, 4.0, 5.0)])
    out = da.embed_batches(FakeDreams(), None, batch, size=2)
    assert out.shape == (5, 1024) and out[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert da.embed_batches(FakeDreams(), None, batch[:0]).shape == (0, 1024)


def test_blocked_knn_matches_brute_force_cosine():
    rng = np.random.default_rng(42)
    references = rng.normal(size=(1000, 16)).astype(np.float32) * rng.uniform(0.5, 3.0, size=(1000, 1)).astype(np.float32)
    queries = rng.normal(size=(7, 16)).astype(np.float32)
    indices, sims = da.knn_cosine(queries, references, k=5, block_rows=128, device="cpu")
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    full = unit(queries) @ unit(references).T
    expected = np.argsort(-full, axis=1)[:, :5]
    assert indices.tolist() == expected.tolist()
    assert np.allclose(sims, np.take_along_axis(full, expected, axis=1), atol=1e-5)


def test_knn_finds_the_query_itself_and_caps_k_at_the_reference_size():
    references = np.eye(4, dtype=np.float32)
    indices, sims = da.knn_cosine(references[[2]], references, k=10, block_rows=3, device="cpu")
    assert indices.shape == (1, 4) and indices[0, 0] == 2 and sims[0, 0] == pytest.approx(1.0)


def test_molecule_neighbors_keep_the_best_cosine_per_structure():
    reference = np.array([ETHANOL, PROPANOL, ETHANOL, None], dtype=object)
    indices = np.array([[0, 1], [2, 3], [1, -1]])
    sims = np.array([[0.9, 0.8], [0.95, 0.99], [0.7, 0.1]])
    found = da.molecule_neighbors(["a", "a", "b"], indices, sims, reference)
    assert found == {"a": {ETHANOL: 0.95, PROPANOL: 0.8}, "b": {PROPANOL: 0.7}}


def test_candidate_score_is_the_best_cosine_times_tanimoto():
    fingerprints = da.FingerprintCache()
    scores = da.candidate_scores([ETHANOL, BENZENE], {ETHANOL: 0.8, TOLUENE: 0.9}, fingerprints)
    assert scores[0] == pytest.approx(0.8)
    assert 0 < scores[1] < 0.9
    assert scores[1] == pytest.approx(0.9 * _tanimoto(BENZENE, TOLUENE))


def test_unreadable_smiles_and_empty_analogs_score_zero():
    fingerprints = da.FingerprintCache()
    assert da.candidate_scores(["not a smiles", ETHANOL], {ETHANOL: 0.5}, fingerprints).tolist() == [0.0, 0.5]
    assert da.candidate_scores([ETHANOL], {"not a smiles": 0.9}, fingerprints).tolist() == [0.0]


def test_analog_ranks_break_ties_by_list_order():
    assert da.analog_ranks(np.array([0.2, 0.9, 0.2, 0.0])).tolist() == [2, 1, 3, 4]
    assert da.analog_ranks(np.zeros(3)).tolist() == [1, 2, 3]


def test_fused_score_is_the_fixed_rrf():
    fused = da.fused_scores(np.array([2, 1]))
    assert fused[0] == pytest.approx(1 / 4 + 0.5 / 5) and fused[1] == pytest.approx(1 / 5 + 0.5 / 4)


def test_without_analog_signal_the_list_does_not_change():
    fingerprints = da.FingerprintCache()
    candidates = [ETHANOL, PROPANOL, BUTANOL, BENZENE]
    assert da.fuse_list(candidates, {TOLUENE: 0.0}, False, fingerprints) == candidates


ANALOGS = {TOLUENE: 1.0, BENZENE: 0.9, PHENOL: 0.8}
LIFTABLE = [ETHANOL, TOLUENE, BENZENE, PHENOL, PROPANOL]


def test_rank1_moves_only_when_it_has_a_poor_analog_rank_and_the_second_candidate_leads():
    fingerprints = da.FingerprintCache()
    free = da.fuse_list(LIFTABLE, ANALOGS, False, fingerprints)
    assert free[:2] == [TOLUENE, ETHANOL] and sorted(free) == sorted(LIFTABLE)
    kept = da.fuse_list(LIFTABLE, ANALOGS, True, fingerprints)
    assert kept == LIFTABLE
    deep = [ETHANOL, PROPANOL, BUTANOL, TOLUENE]
    assert da.fuse_list(deep, {TOLUENE: 1.0}, False, fingerprints)[0] == ETHANOL


def lists():
    return {"m1": list(LIFTABLE), "m2": list(LIFTABLE), "m3": [ETHANOL, PROPANOL], "m4": []}


def test_apply_counts_changes_and_respects_the_rank1_policy():
    neighbors = {"m1": ANALOGS, "m2": ANALOGS, "m4": ANALOGS}
    library_max = {"m1": 0.95, "m2": 0.2}
    new, stats, details = da.apply_dreams(lists(), neighbors, library_max, False, da.FingerprintCache())
    assert new["m1"][0] == ETHANOL and new["m2"][0] == TOLUENE and new["m3"] == lists()["m3"]
    assert (stats["molecules"], stats["rank1_kept"], stats["rank1_changed"]) == (2, 1, 1)
    assert stats["molecules_without_analogs"] == 1 and stats["molecules_without_library_max"] == 0
    assert {d["molecule_id"]: d["rank1_changed"] for d in details}.get("m2") is True
    assert stats["lists_changed"] == len(details)


def test_safe_variant_keeps_every_rank1_and_a_missing_library_score_counts_as_zero():
    neighbors = {"m1": ANALOGS, "m2": ANALOGS}
    new, stats, _ = da.apply_dreams(lists(), neighbors, {}, True, da.FingerprintCache())
    assert new["m1"][0] == new["m2"][0] == ETHANOL and stats["rank1_changed"] == 0 and stats["rank1_kept"] == 2
    new, stats, _ = da.apply_dreams(lists(), neighbors, {}, False, da.FingerprintCache())
    assert new["m1"][0] == TOLUENE and stats["molecules_without_library_max"] == 2


def test_apply_does_not_modify_its_input_and_honours_the_deadline():
    before = lists()
    da.apply_dreams(before, {"m1": {TOLUENE: 1.0}}, {}, False, da.FingerprintCache())
    assert before == lists()
    with pytest.raises(TimeoutError):
        da.apply_dreams(before, {"m1": {TOLUENE: 1.0}}, {}, False, da.FingerprintCache(), deadline=0.0)


def test_find_folder_prefers_the_slug_then_searches_below(tmp_path):
    (tmp_path / "a" / "deep" / "slug").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    for name in da.DREAMS_FILES:
        (tmp_path / "a" / "deep" / "slug" / name).write_bytes(b"")
    assert da.find_folder(da.DREAMS_FILES, [tmp_path / "other", tmp_path / "a"], "slug") == tmp_path / "a" / "deep" / "slug"
    with pytest.raises(FileNotFoundError):
        da.find_folder(da.DREAMS_FILES, [tmp_path / "other"], "slug")


def _tanimoto(a, b):
    from rdkit import DataStructs

    fingerprints = da.FingerprintCache()
    return DataStructs.TanimotoSimilarity(fingerprints.get(a), fingerprints.get(b))
