import numpy as np
import polars as pl

from src.analogs import (
    AnalogSearch,
    analog_score_details,
    analog_scores,
    modified_cosine,
    molecule_analog_scores,
    neutral_masses,
    pool_fingerprint_rows,
    rank_by_analog_score,
    strongest_analogs,
    structure_rows,
    tanimoto_matrix,
)
from src.candidates import CandidatePool
from src.spectra import TOLERANCE, clean_spectrum, cosine_similarity

CH2 = 14.016


def unit(values):
    values = np.sqrt(np.asarray(values, dtype=np.float64))
    return values / np.sqrt(np.sum(values**2))


def test_modified_cosine_of_a_shifted_copy_is_one():
    mz = np.array([60.0, 91.5, 120.25, 180.0])
    intensity = unit([10, 40, 100, 25])
    assert modified_cosine(mz + CH2, intensity, mz, intensity, CH2, TOLERANCE) > 0.9999
    assert cosine_similarity(mz + CH2, intensity.astype(np.float32), mz, intensity.astype(np.float32), TOLERANCE) == 0.0


def test_modified_cosine_without_shift_is_the_plain_cosine():
    mz = np.array([60.0, 91.5, 120.25, 180.0])
    intensity = unit([10, 40, 100, 25])
    assert modified_cosine(mz, intensity, mz, intensity, 0.0, TOLERANCE) > 0.9999


def test_modified_cosine_wrong_shift_does_not_match():
    mz = np.array([60.0, 91.5, 120.25, 180.0])
    intensity = unit([10, 40, 100, 25])
    assert modified_cosine(mz + CH2, intensity, mz, intensity, 0.0, TOLERANCE) == 0.0


def test_modified_cosine_mixes_direct_and_shifted_peaks_one_to_one():
    a_mz = np.array([50.0, 100.0 + CH2])
    b_mz = np.array([50.0, 100.0])
    intensity = unit([1, 1])
    assert modified_cosine(a_mz, intensity, b_mz, intensity, CH2, TOLERANCE) > 0.9999
    one = np.array([1.0])
    assert modified_cosine(np.array([50.0]), one, np.array([50.0]), one, 0.0, TOLERANCE) == 1.0
    # one peak of a facing two peaks of b can use only one of them
    assert modified_cosine(np.array([50.0]), one, np.array([50.0, 50.005]), unit([1, 1]), 0.0, TOLERANCE) < 0.75


def test_neutral_masses_fall_back_to_the_default_adduct_of_the_mode():
    masses = neutral_masses(
        np.array([101.007276, 99.0, 301.007276, 50.0]),
        pl.Series(["[M+H]+", "[M-H]-", "unknown", "[M+Na]+"]),
        pl.Series(["positive", "negative", "positive", "positive"]),
    )
    assert np.allclose(masses, [100.0, 99.0 + 1.007276, 300.0, 50.0 - 22.989218])


def toy_store(spectra):
    """Cleaned flat store, precursors and neutral masses of (peaks, precursor) pairs."""
    mzs, intensities, offsets = [], [], [0]
    for (mz, intensity), precursor in spectra:
        clean_mz, clean_int = clean_spectrum(np.array(mz, dtype=np.float64), np.array(intensity, dtype=np.float64), precursor)
        mzs.append(clean_mz)
        intensities.append(clean_int)
        offsets.append(offsets[-1] + len(clean_mz))
    store = {"mz": np.concatenate(mzs), "intensity": np.concatenate(intensities), "offsets": np.array(offsets, dtype=np.int64)}
    precursors = np.array([precursor for _, precursor in spectra], dtype=np.float64)
    return store, precursors, precursors - 1.007276


BASE = ([55.0, 77.1, 105.2, 150.3, 201.4], [30, 100, 60, 20, 80])


def test_search_finds_the_shifted_analog_and_respects_masks():
    shifted = ([mz + CH2 if mz > 100 else mz for mz in BASE[0]], BASE[1])
    store, precursors, neutral = toy_store([
        (BASE, 301.007276),                            # 0 query
        (shifted, 315.023276),                         # 1 analog, precursor +14.016
        (([60.0, 90.0, 140.0], [100, 50, 20]), 300.0),   # 2 unrelated
        (shifted, 800.0),                              # 3 same peaks but outside the mass window
        (shifted, 315.023276),                         # 4 same as 1, negative mode
    ])
    positive = np.array([True, True, True, True, False])
    search = AnalogSearch(store, precursors, neutral, positive)
    allowed = np.array([False, True, True, True, True])
    rows, sims = search.search(np.array([0]), allowed, kept=4)
    assert rows[0, 0] == 1
    assert sims[0, 0] > 0.99
    assert 3 not in rows[0] and 4 not in rows[0] and 0 not in rows[0]
    rows, _ = search.search(np.array([0]), np.array([False, False, True, True, True]), kept=4)
    assert 1 not in rows[0]
    assert search.exact_top(0, allowed, 1)[0][0] == 1


def test_prefilter_keeps_the_best_spectrum_among_many_decoys():
    rng = np.random.default_rng(42)
    decoys = [(np.sort(rng.uniform(50, 250, 6)).tolist(), rng.uniform(10, 100, 6).tolist()) for _ in range(60)]
    store, precursors, neutral = toy_store([(BASE, 301.007276), (BASE, 301.007276)] + [(d, 300.0) for d in decoys])
    search = AnalogSearch(store, precursors, neutral, np.ones(len(precursors), dtype=bool))
    allowed = np.ones(len(precursors), dtype=bool)
    allowed[0] = False
    rows, sims = search.search(np.array([0]), allowed, kept=5)
    assert rows[0, np.argmax(sims[0])] == 1
    assert 1 in search.exact_top(0, allowed, 1)[0]


def test_strongest_analogs_keeps_the_best_similarity_per_structure():
    structure_of_row = np.array([0, 0, 1, 2])
    structures, values = strongest_analogs(np.array([0, 1, 2, -1]), np.array([0.4, 0.9, 0.5, 0.0], dtype=np.float32), structure_of_row)
    assert structures.tolist() == [0, 1]
    assert np.allclose(values, [0.9, 0.5])


def fingerprint(bits):
    out = np.zeros(2048, dtype=np.uint8)
    out[bits] = 1
    return np.packbits(out)


def test_tanimoto_matrix():
    a, b = fingerprint([1, 2, 3, 4]), fingerprint([3, 4, 5, 6])
    matrix = tanimoto_matrix(np.stack([a, b]), np.stack([a, b, fingerprint([])]))
    assert np.allclose(matrix, [[1.0, 1 / 3, 0.0], [1 / 3, 1.0, 0.0]])


def test_analog_scores_take_the_max_of_cubed_similarity_times_tanimoto():
    a, b = fingerprint([1, 2, 3, 4]), fingerprint([3, 4, 5, 6])
    scores = analog_scores(np.stack([a, b]), np.stack([a, b]), np.array([0.5, 1.0]))
    assert np.allclose(scores, [max(0.125 * 1.0, 1 / 3), max(0.125 / 3, 1.0)])
    assert analog_scores(np.stack([a]), np.empty((0, 256), dtype=np.uint8), np.empty(0)).tolist() == [0.0]


def test_pool_fingerprint_rows_follow_the_mass_order_of_the_pool():
    structures = pl.DataFrame({
        "inchikey14": ["B", "A", "C", "D"], "smiles": ["b", "a", "c", "d"], "exact_mass": [30.0, 10.0, 20.0, None],
    })
    rows = pool_fingerprint_rows(structures)
    pool = CandidatePool(structures)
    assert rows.tolist() == [1, 2, 0]
    assert structures["smiles"].to_numpy()[rows].tolist() == pool.smiles.tolist()
    library = pl.Series(["C", "Z", "A", "C"])
    assert structure_rows(library, structures).tolist() == [2, -1, 1, 2]


def test_molecule_analog_scores_use_the_best_analog_per_structure():
    a, b = fingerprint([1, 2, 3, 4]), fingerprint([3, 4, 5, 6])
    structures = pl.DataFrame({"inchikey14": ["P1", "P2"], "smiles": ["p1", "p2"], "exact_mass": [200.0, 200.0000001]})
    pool = CandidatePool(structures)
    pool_fps = np.stack([b, a])  # parquet order: P1 has b, P2 has a
    fp_rows = np.array([0, 1])
    train_fps = np.stack([a])
    structure_of_row = np.array([0, 0, 0])
    scores = molecule_analog_scores(
        np.array([0, 1]), fp_rows, np.array([[0, 1, -1]]), np.array([[0.5, 0.9, 0.0]], dtype=np.float32),
        structure_of_row, pool_fps, train_fps,
    )
    assert np.allclose(scores, [0.9**3 / 3, 0.9**3])
    assert rank_by_analog_score(pool, np.array([0, 1]), scores, 200.0).tolist() == [1, 0]
    assert rank_by_analog_score(pool, np.array([0, 1]), np.zeros(2, dtype=np.float32), 200.0).tolist() == [0, 1]


def test_analog_score_details_agree_with_analog_scores():
    rng = np.random.default_rng(42)
    candidates = np.packbits(rng.integers(0, 2, (6, 64)).astype(np.uint8), axis=1)
    analogs = np.packbits(rng.integers(0, 2, (4, 64)).astype(np.uint8), axis=1)
    sims = np.array([0.9, 0.6, 0.8, 0.3], np.float32)
    details = analog_score_details(candidates, analogs, sims)
    assert np.allclose(details[:, 0], analog_scores(candidates, analogs, sims))
    assert np.allclose(details[:, 0], details[:, 1] ** 3 * details[:, 2])


def test_search_is_exact_against_a_brute_force_scan_with_ties():
    rng = np.random.default_rng(42)
    spectra = []
    for _ in range(120):
        peaks = np.sort(rng.choice(np.arange(50, 300, 0.05), 8, replace=False)).tolist()
        spectra.append(((peaks, rng.uniform(5, 100, 8).tolist()), float(rng.uniform(280, 320))))
    spectra += [spectra[3], spectra[3], spectra[7]]  # exact duplicates: ties at the same similarity
    store, precursors, neutral = toy_store([(BASE, 301.007276)] + spectra)
    search = AnalogSearch(store, precursors, neutral, np.ones(len(precursors), dtype=bool))
    allowed = np.ones(len(precursors), dtype=bool)
    allowed[0] = False
    for kept in (5, 20):
        rows, sims = search.search(np.array([0]), allowed, kept=kept)
        brute_rows, brute_sims = search.exact_top(0, allowed, kept)
        found = rows[0][rows[0] >= 0]
        assert found.tolist() == brute_rows[sims[0][: len(found)] > 0].tolist()[: len(found)]
        assert np.allclose(sims[0][: len(found)], brute_sims[: len(found)])
