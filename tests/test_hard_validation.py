import numpy as np
import polars as pl
import pytest

from src.analogs import AnalogSearch
from src.hard_validation import (
    calibration_table, exact_scenarios, hard_mask, nearest_neighbor,
    reciprocal_rank, scaffold_mask, truth_similarities,
)
from src.validation import library_mask


def test_tanimoto_uses_packed_bits_and_handles_empty_fingerprints():
    fps = np.array([[0b11110000], [0b00111100], [0], [0b11110000]], np.uint8)
    assert np.allclose(truth_similarities(fps[0], fps), [1, 1 / 3, 0, 1])
    assert np.array_equal(truth_similarities(fps[2], fps), np.zeros(4))


def test_masks_preserve_matching_key_exclusion_and_hide_all_neighbor_spectra():
    meta = pl.DataFrame({"inchikey14": ["truth", "tautomer", "neighbor", "far", "neighbor"]})
    queries = pl.DataFrame({"row_idx": [0], "split": ["np"], "molecule_id": ["truth"]})
    base = library_mask(meta, queries, "np", "class2", {"truth": "K", "tautomer": "K"})
    structure_rows = np.array([0, 1, 2, 3, 2])
    similarities = np.array([1.0, 0.2, 0.8, 0.6])
    assert hard_mask(base, structure_rows, similarities, 1.0).tolist() == [False, False, True, True, True]
    assert hard_mask(base, structure_rows, similarities, 0.8).tolist() == [False, False, False, True, False]
    assert not hard_mask(base, structure_rows, similarities, 0.6).any()
    assert nearest_neighbor(similarities, np.unique(structure_rows[base])) == 0.8


def test_tau_one_keeps_distinct_matching_keys_with_identical_fingerprints():
    base = np.array([False, True])
    assert hard_mask(base, np.array([0, 1]), np.ones(2), 1.0).tolist() == [False, True]
    assert not hard_mask(base, np.array([0, 1]), np.ones(2), 0.95).any()
    assert base.tolist() == [False, True]


def test_scaffold_rule_hides_all_spectra_but_does_not_collapse_acyclic_structures():
    base = np.array([False, True, True, True])
    structures = np.array([0, 1, 1, 2])
    scaffolds = np.array(["ring", "ring", ""], dtype=object)
    assert scaffold_mask(base, structures, scaffolds, 0).tolist() == [False, False, False, True]
    assert np.array_equal(scaffold_mask(base, structures, scaffolds, 2), base)
    assert nearest_neighbor(np.zeros(2), np.array([], int)) is None


@pytest.mark.parametrize("tau", [0, -0.1, 1.01, np.nan])
def test_invalid_tau_is_rejected(tau):
    with pytest.raises(ValueError):
        hard_mask(np.ones(1, bool), np.array([0]), np.ones(1), tau)


def test_unknown_structure_mapping_cannot_index_the_last_fingerprint():
    with pytest.raises(ValueError):
        hard_mask(np.ones(1, bool), np.array([-1]), np.ones(2), 0.9)


def test_shared_exact_scan_agrees_with_exhaustive_search_for_each_mask():
    rng = np.random.default_rng(42)
    mz = [np.array([55, 80, 110, 135], np.float32)]
    intensity = [np.full(4, 0.5, np.float32)]
    for _ in range(35):
        mz.append(np.sort(rng.choice(np.arange(50, 150, 0.01), 8, replace=False)).astype(np.float32))
        weights = rng.uniform(0.1, 1, 8)
        intensity.append((weights / np.linalg.norm(weights)).astype(np.float32))
    mz += [mz[0], mz[0], mz[0]]
    intensity += [intensity[0], intensity[0], intensity[0]]
    offsets = np.r_[0, np.cumsum([len(row) for row in mz])].astype(np.int64)
    store = {"mz": np.concatenate(mz), "intensity": np.concatenate(intensity), "offsets": offsets}
    precursor = np.full(len(mz), 200.0)
    positive = np.ones(len(mz), bool)
    positive[3] = False
    search = AnalogSearch(store, precursor, precursor - 1, positive)
    masks = [np.ones(len(mz), bool), np.ones(len(mz), bool), np.zeros(len(mz), bool)]
    masks[0][0] = False
    masks[1][[0, 36, 37]] = False
    queries = np.array([0, 3], np.int64)
    found, values = exact_scenarios(search, queries, masks, kept=5)
    for s, mask in enumerate(masks):
        for at, query in enumerate(queries):
            brute_rows, brute_values = search.exact_top(int(query), mask, 5)
            present = brute_values > 0
            actual = found[s, at] >= 0
            assert np.array_equal(found[s, at][actual], brute_rows[present])
            assert np.allclose(values[s, at][actual], brute_values[present])


def test_calibration_uses_fixed_np_class1_and_requires_both_lb_points():
    scores = pl.DataFrame([
        {"split": split, "scenario": "0.8", "method": method, "mrr": score}
        for split in ("np", "control")
        for method, score in (("v1", 0.22), ("v2", 0.33), ("v3", 0.35))
    ])
    result = calibration_table(scores, {"v1": 0.87, "v2": 0.91, "v3": 0.92}, tolerance=0.005)
    assert np.allclose(result["v1"], 0.186)
    assert np.allclose(result["v2"], 0.2395)
    assert np.allclose(result["v3"], 0.2495)
    assert result["joint_fit"].to_list() == [True, True]
    assert not calibration_table(scores, {"v1": 0.5, "v2": 0.91, "v3": 0.92})["joint_fit"].any()


def test_reciprocal_rank_is_limited_to_25_matching_keys():
    assert reciprocal_rank("truth", ["decoy", "truth"]) == 0.5
    assert reciprocal_rank("truth", [str(i) for i in range(25)] + ["truth"]) == 0
