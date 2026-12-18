"""Targeted unit tests for src/rr_data.py."""

import numpy as np
import polars as pl
import pytest

from src.metric import structure_key
from src.rr_data import (
    H_MASS,
    MAX_FRAG_MASSES,
    MAX_PEAKS,
    PROTON,
    build_fragment_cache,
    clamp_workers,
    clean_rr_spectrum,
    compute_strict_split,
    evaluate_baseline,
    explained_intensity,
    ionic_fragment_masses,
    neutral_fragment_masses,
    random_mrr_expected,
    rank_candidates_explained,
    select_candidates_for_spectrum,
)


def test_clean_rr_spectrum_filters_precursor_caps_100_and_normalizes():
    mz = np.concatenate([np.linspace(50.0, 190.0, 120), np.array([199.4, 199.6, 200.0])])
    intensity = np.concatenate([np.arange(1, 121, dtype=np.float64), np.array([1000.0, 1000.0, 1000.0])])
    cmz, cint = clean_rr_spectrum(mz, intensity, 200.0)
    assert len(cmz) == MAX_PEAKS
    assert np.all(cmz <= 199.5)
    assert np.all(np.diff(cmz) > 0)
    assert float(np.sum(cint)) == pytest.approx(1.0, abs=1e-5)
    assert cmz[-1] == pytest.approx(199.4, abs=1e-4)

    empty_mz, empty_int = clean_rr_spectrum(np.array([199.6, 200.0]), np.array([1.0, 1.0]), 200.0)
    assert len(empty_mz) == 0 and len(empty_int) == 0


def test_strict_split_zero_overlap_and_val_negative_flagging():
    taut_a1 = structure_key("CC(=O)N")
    taut_a2 = structure_key("CC(O)=N")
    assert taut_a1 == taut_a2

    keys = np.array([taut_a1, taut_a2] + [f"MOCKKEY{i:07d}" for i in range(40)])
    train_idx, val_idx = compute_strict_split(keys, val_size=0.2, seed=42)
    train_set = set(keys[train_idx].tolist())
    val_set = set(keys[val_idx].tolist())
    assert len(train_set & val_set) == 0
    assert (taut_a1 in train_set) != (taut_a1 in val_set)

    val_truth = next(iter(val_set))
    train_truth = next(iter(train_set))
    cands = [(train_truth, "coconut", True), ("DECOYKEY000001", "pubchem", False)]
    sel = select_candidates_for_spectrum(10, val_truth, cands, train_set)
    assert sel["n_candidates"] == 3
    assert sel["n_negatives"] == 2
    assert sel["low_negatives"] is True
    assert sel["has_val_neg_in_train"] is True
    assert sel["candidate_inchikey14"][sel["truth_index"]] == val_truth
    idx_train_neg = sel["candidate_inchikey14"].index(train_truth)
    assert sel["candidate_in_train_split"][idx_train_neg] is True


def test_fragments_of_known_molecules():
    # Ethanol: CH3-CH2-OH -> 1-cut acyclic breaks C-C and C-O
    eth_frags = neutral_fragment_masses("CCO")
    expected = np.sort(
        np.array([
            12.0 + 3 * H_MASS,               # CH3
            15.9949146196 + H_MASS,          # OH
            24.0 + 5 * H_MASS,               # CH3-CH2
            12.0 + 15.9949146196 + 3 * H_MASS,  # CH2-OH
        ], dtype=np.float32)
    )
    assert len(eth_frags) == 4
    assert np.allclose(eth_frags, expected, atol=1e-4)

    # Benzene: 0 acyclic bonds, 15 same-ring pairs -> (CH)_k for k=1..5
    benz_frags = neutral_fragment_masses("c1ccccc1")
    ch_mass = 12.0 + H_MASS
    expected_benz = np.array([k * ch_mass for k in range(1, 6)], dtype=np.float32)
    assert len(benz_frags) == 5
    assert np.allclose(benz_frags, expected_benz, atol=1e-4)

    # Polarity + H shifts -2..+2
    pos_ions = ionic_fragment_masses(eth_frags, "positive")
    neg_ions = ionic_fragment_masses(eth_frags, "negative")
    assert np.all(np.diff(pos_ions) > 0)
    assert np.all(np.diff(neg_ions) > 0)
    assert np.any(np.isclose(pos_ions, expected[0] + PROTON, atol=1e-4))
    assert np.any(np.isclose(neg_ions, expected[0] - PROTON - 2 * H_MASS, atol=1e-4))

    # Max 2000 masses cap
    many = np.linspace(50.0, 900.0, 600, dtype=np.float32)
    capped = ionic_fragment_masses(many, "positive", max_masses=MAX_FRAG_MASSES)
    assert len(capped) == MAX_FRAG_MASSES
    assert np.all(np.diff(capped) > 0)


def test_fragment_cache_resume_and_peak_matching(tmp_path):
    cache_dir = tmp_path / "fragments_cache"
    res1 = build_fragment_cache([("KEY1", "CCO")], cache_dir, workers=1)
    assert res1["newly_computed"] == 1
    res2 = build_fragment_cache([("KEY1", "CCO"), ("KEY2", "c1ccccc1")], cache_dir, workers=1)
    assert res2["cached_before"] == 1
    assert res2["newly_computed"] == 1
    assert res2["total_unique"] == 2

    # Peak matching at 0.01 Da tolerance, single-count per peak
    p_mz = np.array([100.000, 150.000, 200.000], dtype=np.float32)
    p_int = np.array([0.5, 0.3, 0.2], dtype=np.float32)
    f_mz = np.array([99.992, 100.004, 150.015], dtype=np.float32)
    assert explained_intensity(p_mz, p_int, f_mz, 0.01) == pytest.approx(0.5, abs=1e-6)


def test_baseline_ranking_and_worker_cap(tmp_path):
    assert clamp_workers(16) == 4
    assert clamp_workers(0) == 1
    assert random_mrr_expected(50, 25) == pytest.approx(sum(1.0 / r for r in range(1, 26)) / 50.0, abs=1e-6)

    # Synthetic baseline evaluation where truth explains 100% and decoy explains 0%
    cache_dir = tmp_path / "fragments_cache"
    eth_ik = structure_key("CCO")
    benz_ik = structure_key("c1ccccc1")
    build_fragment_cache([(eth_ik, "CCO"), (benz_ik, "c1ccccc1")], cache_dir, workers=1)

    eth_ions = ionic_fragment_masses(neutral_fragment_masses("CCO"), "positive")
    peak_mz = np.array([float(eth_ions[0]), float(eth_ions[2])], dtype=np.float32)
    peak_int = np.array([0.6, 0.4], dtype=np.float32)

    order, scores = rank_candidates_explained(
        peak_mz,
        peak_int,
        "positive",
        [benz_ik, eth_ik],
        {},
        {eth_ik: neutral_fragment_masses("CCO"), benz_ik: neutral_fragment_masses("c1ccccc1")},
    )
    assert order[0] == 1
    assert scores[1] == pytest.approx(1.0, abs=1e-5)

    val_dir = tmp_path / "val"
    val_dir.mkdir(parents=True)
    pl.DataFrame({
        "polarity": ["positive"],
        "peak_mz": [peak_mz.tolist()],
        "peak_intensity": [peak_int.tolist()],
        "truth_inchikey14": [eth_ik],
        "n_candidates": [2],
        "candidate_inchikey14": [[benz_ik, eth_ik]],
    }).write_parquet(val_dir / "part_0000.parquet")

    report = evaluate_baseline(val_dir, cache_dir)
    assert report["n_val_spectra"] == 1
    assert report["mrr_25"] == 1.0
    assert report["top1"] == 1.0
    assert report["random_mrr_25_expected"] == pytest.approx(0.75, abs=1e-6)
