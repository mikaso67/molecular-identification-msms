import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from src import pubchem_channel as pc
from src.pubchem_index import load_index

SMILES = ["CCO", "c1ccccc1", "CCN", "C(", "CC(=O)O", "CCCO", "CCCC", "C1CC1"]
MASS = np.array([200.0, 200.0001, 200.0002, 200.0003, 200.0004, 200.0005, 200.0006, 300.0])
LSID = np.array([1, 5, 3, 2, 4, 0, 6, 9], dtype=np.float16)
LPMID = np.array([0, 1, 0, 0, 2, 0, 0, 0], dtype=np.float16)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("channel_index")
    encoded = [text.encode() for text in SMILES]
    np.save(root / "mass.npy", MASS)
    np.save(root / "off.npy", np.concatenate([[0], np.cumsum([len(e) for e in encoded])]).astype(np.int64))
    np.save(root / "smiles.npy", np.frombuffer(b"".join(encoded), dtype=np.uint8))
    np.save(root / "ik14.npy", np.array([f"KEY{i:011d}" for i in range(len(SMILES))], dtype="S14"))
    np.save(root / "cid.npy", np.arange(len(SMILES), dtype=np.uint32))
    for name, values in (("lsid", LSID), ("lpmid", LPMID), ("lcid", np.zeros(len(SMILES), dtype=np.float16))):
        np.save(root / f"{name}.npy", values)
    return root


@pytest.fixture(scope="module")
def index(folder):
    return load_index(folder)


def test_window_rows_without_cap_is_the_whole_window(index):
    rows, pop, mass_error, size = pc.window_rows(index, 200.0003, ppm=10.0)
    assert rows.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert size == 7
    assert pop.dtype == np.float32 and pop.tolist() == [1, 6, 3, 2, 6, 0, 6]
    assert mass_error[3] == pytest.approx(0.0, abs=1e-6)


def test_window_rows_cap_keeps_the_most_popular_then_the_smaller_mass_error(index):
    rows, pop, mass_error, size = pc.window_rows(index, 200.0003, ppm=10.0, cap=3)
    assert size == 7
    assert rows.tolist() == [4, 1, 6]  # three rows with pop 6, smaller mass error first
    assert pop.tolist() == [6, 6, 6]


def test_window_rows_empty_window(index):
    rows, pop, mass_error, size = pc.window_rows(index, 250.0)
    assert len(rows) == len(pop) == len(mass_error) == size == 0


def test_morgan_packed_matches_rdkit_and_leaves_unparsable_rows_empty(index):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    packed = pc.morgan_packed(index, generator, np.array([0, 3, 1]))
    expected = np.packbits(np.array(list(generator.GetFingerprint(Chem.MolFromSmiles("CCO"))), dtype=np.uint8))
    assert packed.shape == (3, 256)
    assert (packed[0] == expected).all()
    assert not packed[1].any()
    assert packed[2].any()


def test_fingerprint_pool_workers_give_the_serial_result(folder, index):
    rows = np.array([0, 1, 2, 4, 5, 6, 7])
    serial = pc.FingerprintPool(folder, workers=0)
    parallel = pc.FingerprintPool(folder, workers=2)
    try:
        assert (parallel.fingerprints(rows) == serial.fingerprints(rows)).all()
    finally:
        parallel.close()
        serial.close()


def test_z_score_is_zero_for_constant_or_single_values():
    assert pc.z_score(np.array([2.0, 2.0, 2.0])).tolist() == [0, 0, 0]
    assert pc.z_score(np.array([5.0])).tolist() == [0]
    assert pc.z_score(np.array([1.0, 3.0])).tolist() == [-1.0, 1.0]


def test_channel_scores_combine_the_three_signals():
    rng = np.random.default_rng(42)
    packed = rng.integers(0, 256, (6, 256), dtype=np.uint8)
    pop = rng.random(6).astype(np.float32)
    probs = rng.random(2048).astype(np.float32)
    analog_fps = rng.integers(0, 256, (2, 256), dtype=np.uint8)
    analog_sims = np.array([0.9, 0.5], dtype=np.float32)
    scores = pc.channel_scores(packed, pop, probs, analog_fps, analog_sims)

    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    left, right = bits, np.unpackbits(analog_fps, axis=1).astype(np.float32)
    shared = left @ right.T
    tanimoto = shared / (left.sum(1)[:, None] + right.sum(1)[None, :] - shared)
    analog = (tanimoto * analog_sims**3).max(axis=1)
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    fp = bits @ np.log(clipped) + (1 - bits) @ np.log(1 - clipped)

    def z(values):
        return (values - values.mean()) / values.std()

    assert scores == pytest.approx(0.3 * z(analog) + 0.7 * z(fp) + 0.25 * pop, abs=1e-4)


def test_channel_scores_without_analogs_use_only_fingerprint_and_popularity():
    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, (4, 256), dtype=np.uint8)
    pop = np.array([0, 1, 2, 3], dtype=np.float32)
    probs = rng.random(2048).astype(np.float32)
    with_none = pc.channel_scores(packed, pop, probs, np.zeros((0, 256), np.uint8), np.zeros(0, np.float32))
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    fp = bits @ np.log(np.clip(probs, 1e-6, 1 - 1e-6)) + (1 - bits) @ np.log(1 - np.clip(probs, 1e-6, 1 - 1e-6))
    assert with_none == pytest.approx(0.7 * pc.z_score(fp) + 0.25 * pop, abs=1e-4)


class FakeKeys:
    """Matching key = the SMILES without its stereo marks, like a tautomer collapse."""

    def get_many(self, inchikey14s, smiles):
        assert all(len(ik) == 14 for ik in inchikey14s)
        return [text.replace("@", "") for text in smiles]


def test_first_unique_rows_skips_duplicate_keys(index):
    rows = np.array([4, 0, 0, 1, 2, 5])
    keys, smiles = pc.first_unique_rows(index, FakeKeys(), rows, depth=4)
    assert keys == ["CC(=O)O", "CCO", "c1ccccc1", "CCN"]
    assert smiles == keys


def test_first_unique_rows_stops_at_depth(index):
    keys, _ = pc.first_unique_rows(index, FakeKeys(), np.array([0, 1, 2, 4]), depth=2)
    assert keys == ["CCO", "c1ccccc1"]


def entries(*keys):
    return [(key, key.lower()) for key in keys]


def test_merge_ranked_with_weight_zero_keeps_the_first_list():
    merged = pc.merge_ranked(entries("A", "B", "C"), entries("X", "C", "Y"), weight=0.0, size=3)
    assert [key for key, _ in merged] == ["A", "B", "C"]


def test_merge_ranked_adds_the_scores_of_a_key_in_both_lists():
    merged = pc.merge_ranked(entries("A", "B", "C"), entries("C", "X"), weight=2.0, size=4)
    # C: 1/6 + 2/4 = 0.667, A: 1/4, X: 2/5 = 0.4, B: 1/5
    assert [key for key, _ in merged] == ["C", "X", "A", "B"]


def test_merge_ranked_keeps_the_first_list_smiles_for_a_shared_key_and_cuts_at_size():
    merged = pc.merge_ranked([("A", "first")], [("A", "second"), ("B", "b")], weight=1.0, size=2)
    assert merged == [("A", "first"), ("B", "b")]
    assert len(pc.merge_ranked(entries("A", "B", "C"), entries("X", "Y"), weight=1.0, size=2)) == 2


def test_merge_with_tier_leaves_the_tier_on_top():
    pool_list = entries("T1", "T2", "A", "B")
    merged = pc.merge_with_tier(pool_list, tier=2, pubchem_list=entries("X", "B"), weight=5.0, size=4)
    assert [key for key, _ in merged][:2] == ["T1", "T2"]
    assert [key for key, _ in merged][2:] == ["X", "B"]


def test_merge_with_tier_keeps_the_pubchem_ranks_of_the_tier_keys():
    pool_list = entries("T1", "A", "B")
    merged = pc.merge_with_tier(pool_list, tier=1, pubchem_list=entries("T1", "X", "A"), weight=1.0, size=3)
    # below the tier: A 1/4 + 1/6, B 1/5, X 1/5; T1 gets no PubChem term and cannot reappear
    assert [key for key, _ in merged] == ["T1", "A", "B"]


def test_merge_with_tier_larger_than_the_list_size_returns_the_tier_only():
    pool_list = entries("T1", "T2", "T3", "A")
    assert pc.merge_with_tier(pool_list, tier=3, pubchem_list=entries("X"), weight=1.0, size=2) == pool_list[:2]


def test_merge_with_tier_weight_zero_reproduces_the_pool_ranking():
    pool_list = entries(*"ABCDEFGH")
    merged = pc.merge_with_tier(pool_list, tier=1, pubchem_list=entries("X", "Y", "Z"), weight=0.0, size=5)
    assert merged == pool_list[:5]


def test_morgan_counts_match_rdkit_clip_at_255_and_leave_unparsable_rows_empty(index):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    counts = pc.morgan_counts(index, generator, np.array([4, 3, 1]))
    expected = np.minimum(generator.GetCountFingerprintAsNumPy(Chem.MolFromSmiles("CC(=O)O")), 255)
    assert counts.dtype == np.uint8 and counts.shape == (3, 2048)
    assert (counts[0] == expected).all()
    assert not counts[1].any()


def test_counts_are_consistent_with_packed_bits_and_across_workers(folder):
    rows = np.array([0, 1, 2, 4, 5, 6, 7])
    serial = pc.FingerprintPool(folder, workers=0)
    parallel = pc.FingerprintPool(folder, workers=2)
    try:
        counts = serial.counts(rows)
        assert (parallel.counts(rows) == counts).all()
        assert (np.packbits(counts > 0, axis=1) == serial.fingerprints(rows)).all()
    finally:
        parallel.close()
        serial.close()


def _window(seed=3, size=6):
    rng = np.random.default_rng(seed)
    counts = (rng.random((size, 2048)) < 0.03).astype(np.uint8) * rng.integers(1, 4, (size, 2048)).astype(np.uint8)
    return counts, rng.random(size).astype(np.float32), rng.normal(size=size).astype(np.float32)


def _analogs():
    return np.packbits(_window(4, 2)[0] > 0, axis=1), np.array([0.9, 0.5], dtype=np.float32)


def test_contrastive_channel_scores_combine_analog_contrastive_and_popularity():
    counts, pop, contrastive = _window()
    analog_fps, sims = _analogs()
    scores = pc.contrastive_channel_scores(counts, pop, contrastive, analog_fps, sims)
    analog = pc.analog_score_details(np.packbits(counts > 0, axis=1), analog_fps, sims)[:, 0]
    assert scores == pytest.approx(0.3 * pc.z_score(analog) + 0.7 * pc.z_score(contrastive) + 0.25 * pop, abs=1e-5)


def test_contrastive_channel_scores_without_the_analog_term():
    counts, pop, contrastive = _window()
    analog_fps, sims = _analogs()
    scores = pc.contrastive_channel_scores(counts, pop, contrastive, analog_fps, sims, list_b="contrastive+pop")
    assert scores == pytest.approx(pc.z_score(contrastive) + 0.25 * pop, abs=1e-6)


def test_contrastive_channel_scores_without_known_analogs():
    counts, pop, contrastive = _window()
    scores = pc.contrastive_channel_scores(counts, pop, contrastive, np.zeros((0, 256), np.uint8), np.zeros(0, np.float32))
    assert scores == pytest.approx(0.7 * pc.z_score(contrastive) + 0.25 * pop, abs=1e-6)


def test_contrastive_channel_scores_reject_an_unknown_list_b():
    counts, pop, contrastive = _window()
    with pytest.raises(ValueError):
        pc.contrastive_channel_scores(counts, pop, contrastive, np.zeros((0, 256), np.uint8), np.zeros(0, np.float32), "fp+pop")


def test_ensemble_channel_scores_combine_analog_the_two_signals_and_popularity():
    counts, pop, contrastive = _window()
    rich = np.random.default_rng(7).normal(size=len(counts)).astype(np.float32)
    analog_fps, sims = _analogs()
    scores = pc.contrastive_channel_scores(counts, pop, contrastive, analog_fps, sims, "analog+ensemble+pop", rich)
    analog = pc.analog_score_details(np.packbits(counts > 0, axis=1), analog_fps, sims)[:, 0]
    ensemble = pc.z_score(contrastive) + 0.5 * pc.z_score(rich)
    assert scores == pytest.approx(0.3 * pc.z_score(analog) + 0.7 * pc.z_score(ensemble) + 0.25 * pop, abs=1e-5)


def test_ensemble_channel_scores_need_the_rich_scores():
    counts, pop, contrastive = _window()
    with pytest.raises(ValueError):
        pc.contrastive_channel_scores(counts, pop, contrastive, np.zeros((0, 256), np.uint8), np.zeros(0, np.float32), "analog+ensemble+pop")


def test_rich_fingerprints_are_computed_by_the_workers_and_match_the_serial_result(folder):
    from src.rich_fp import RichFingerprinter

    kept = np.sort(np.random.default_rng(3).choice(8359, 300, replace=False))
    rows = np.arange(len(SMILES))
    serial = pc.FingerprintPool(folder, workers=0, rich_bits=kept)
    parallel = pc.FingerprintPool(folder, workers=2, rich_bits=kept)
    try:
        expected = RichFingerprinter(kept).packed(SMILES)
        assert np.array_equal(serial.rich(rows), expected)
        assert np.array_equal(parallel.rich(rows), expected)
    finally:
        serial.close()
        parallel.close()


def test_ranked_window_with_the_ensemble_follows_the_ensemble_score_when_popularity_is_flat(folder, index):
    kept = np.arange(300)
    pool = pc.FingerprintPool(folder, workers=0, rich_bits=kept)
    contrastive = np.array([0.5, 0.1, 0.9, 0.2, 0.3, 0.0, 0.7], dtype=np.float32)
    rich = np.array([0.0, 2.0, 1.0, 0.5, 0.1, 3.0, 0.2], dtype=np.float32)
    seen = {}

    def score_rich(packed):
        seen["shape"] = packed.shape
        return rich

    try:
        rows = pc.ranked_window_contrastive(
            index, pool, 200.0003, lambda counts: contrastive, np.zeros((0, 256), np.uint8), np.zeros(0, dtype=np.int64),
            np.zeros(0, np.float32), list_b="analog+ensemble+pop", score_rich=score_rich,
        )
    finally:
        pool.close()
    pop = np.array([1, 6, 3, 2, 6, 0, 6], dtype=np.float32)
    expected = 0.7 * pc.z_score(pc.z_score(contrastive) + 0.5 * pc.z_score(rich)) + 0.25 * pop
    assert seen["shape"] == (7, 38)
    assert rows.tolist() == np.argsort(-expected, kind="stable").tolist()


def test_ranked_window_contrastive_follows_the_contrastive_score_when_popularity_is_flat(folder, index):
    pool = pc.FingerprintPool(folder, workers=0)
    seen = {}
    flat = [0.5, 0.1, 0.9, 0.2, 0.3, 0.0, 0.7]  # rows 0..6 of the window; pop is 1, 6, 3, 2, 6, 0, 6 and adds to this

    def score_counts(counts):
        seen["shape"] = counts.shape
        return np.array(flat, dtype=np.float32)

    try:
        rows = pc.ranked_window_contrastive(
            index, pool, 200.0003, score_counts, np.zeros((0, 256), np.uint8), np.zeros(0, dtype=np.int64),
            np.zeros(0, np.float32), list_b="contrastive+pop",
        )
    finally:
        pool.close()
    expected_scores = pc.z_score(np.array(flat, dtype=np.float32)) + 0.25 * np.array([1, 6, 3, 2, 6, 0, 6], dtype=np.float32)
    assert seen["shape"] == (7, 2048)
    assert rows.tolist() == np.argsort(-expected_scores, kind="stable").tolist()


def test_ranked_window_contrastive_empty_window(folder, index):
    pool = pc.FingerprintPool(folder, workers=0)
    try:
        rows = pc.ranked_window_contrastive(
            index, pool, 250.0, lambda counts: np.zeros(len(counts)), np.zeros((0, 256), np.uint8),
            np.zeros(0, dtype=np.int64), np.zeros(0, np.float32),
        )
    finally:
        pool.close()
    assert len(rows) == 0
