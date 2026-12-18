"""Targeted unit tests for T-103 v2 data preparation, canonicalization, and no-spectrum ablation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_rr import (  # noqa: E402
    blind_truth_loss,
    build_other_molecule_derangement,
    random_order_mrr,
    predict_val_scores_no_spectrum,
)
from src.rr_data import (  # noqa: E402
    build_fragment_cache,
    build_fragment_cache_v2,
    canonicalize_smiles_tautomer,
    compute_formula_split,
    select_candidates_for_spectrum_v2,
)
from src.rr_model import RerankerModel, prepare_cpu_batch_from_smiles  # noqa: E402


def test_compute_formula_split_forces_bench_and_zero_overlap():
    formulas = np.array(
        ["BENCH_F1", "BENCH_F1", "BENCH_F2"] + [f"F{i:03d}" for i in range(40) for _ in range(3)]
    )
    forced = {"BENCH_F1", "BENCH_F2"}
    tr_idx, va_idx = compute_formula_split(formulas, forced, val_size=0.10, seed=42)
    tr_forms = set(formulas[tr_idx].tolist())
    va_forms = set(formulas[va_idx].tolist())
    assert len(tr_forms & va_forms) == 0
    assert forced <= va_forms
    assert len(tr_idx) + len(va_idx) == len(formulas)

    # Linked protonation formulas sharing the same truth_inchikey14 stay together
    linked_f = np.array(["BENCH_F1", "BENCH_F1_POS"] + [f"F{i:03d}" for i in range(20)])
    linked_k = np.array(["SHARED_IK", "SHARED_IK"] + [f"IK{i:03d}" for i in range(20)])
    tr_l, va_l = compute_formula_split(linked_f, {"BENCH_F1"}, val_size=0.10, seed=42, truth_keys=linked_k)
    assert len(set(linked_f[tr_l]) & set(linked_f[va_l])) == 0
    assert len(set(linked_k[tr_l]) & set(linked_k[va_l])) == 0
    assert "BENCH_F1_POS" in set(linked_f[va_l])


def test_select_candidates_v2_half_pop_half_uniform_and_excludes_truth():
    pool_entries = [("TRUTH_IK", "train", True, False, 10.0, "both")]
    # 30 popular PubChem candidates (high pop on POP_00) and 40 uniform PubChem candidates
    for i in range(30):
        pop = 15.0 if i == 0 else 2.0
        pool_entries.append((f"POP_{i:02d}", "pubchem", False, False, pop, "pubchem_pop"))
    for i in range(40):
        pool_entries.append((f"UNI_{i:02d}", "pubchem", False, False, 0.7, "pubchem_uni"))
    pool_entries.append(("COCO_00", "coconut", False, False, 6.0, "both"))

    pop0_in_pop_half = 0
    pop0_in_uni_half = 0
    for sid in range(100):
        tidx, nc, nneg, low_neg, val_neg_tr, ciks, csrcs, cint, cints, cmodes = select_candidates_for_spectrum_v2(
            sid, "TRUTH_IK", False, pool_entries, max_negatives=49, seed=42
        )
        assert nc == 50
        assert nneg == 49
        assert ciks[tidx] == "TRUTH_IK"
        assert ciks.count("TRUTH_IK") == 1
        assert len(set(ciks)) == 50
        assert cmodes.count("truth") == 1
        assert cmodes.count("pop") in (24, 25)
        assert cmodes.count("uni") in (24, 25)
        assert cmodes.count("pop") + cmodes.count("uni") == 49
        assert val_neg_tr is False
        for ik, m in zip(ciks, cmodes):
            if ik == "POP_00":
                if m == "pop":
                    pop0_in_pop_half += 1
                elif m == "uni":
                    pop0_in_uni_half += 1
    assert pop0_in_pop_half > 80
    assert pop0_in_uni_half == 0


def test_tautomer_canonicalization_and_seed_cache_reuse(tmp_path):
    amide = "CC(=O)Nc1ccccc1"
    imidic = "CC(O)=Nc1ccccc1"
    c1 = canonicalize_smiles_tautomer(amide)
    c2 = canonicalize_smiles_tautomer(imidic)
    assert c1 == c2

    # Same SMILES features when canonicalize_tautomer=True
    pmz = np.array([94.065, 136.076], dtype=np.float32)
    pint = np.array([0.6, 0.4], dtype=np.float32)
    b1 = prepare_cpu_batch_from_smiles(pmz, pint, "positive", [amide], canonicalize_tautomer=True)
    b2 = prepare_cpu_batch_from_smiles(pmz, pint, "positive", [imidic], canonicalize_tautomer=True)
    assert torch.equal(b1["fp_counts"], b2["fp_counts"])
    assert torch.allclose(b1["frag_mz"], b2["frag_mz"])
    assert torch.allclose(b1["baseline_score"], b2["baseline_score"])

    # Seed cache reuse: unchanged molecule reused, tautomer-changed molecule recomputed
    seed_dir = tmp_path / "seed_cache"
    v2_dir = tmp_path / "v2_cache"
    build_fragment_cache([("KEY_BENZ", "c1ccccc1"), ("KEY_AMIDE", amide)], seed_dir, workers=1)
    stats, cmap = build_fragment_cache_v2(
        [("KEY_BENZ", "c1ccccc1"), ("KEY_AMIDE", amide), ("KEY_ETH", "CCO")],
        v2_dir,
        seed_cache_dir=seed_dir,
        workers=1,
    )
    assert cmap["KEY_AMIDE"] == c1
    assert stats["reused_from_seed"] >= 1
    assert stats["total_unique"] == 3


def test_no_spectrum_ablation_derangement_and_zeroing():
    class _MockSplit:
        n_spectra = 6
        truth_index = np.array([0, 1, 0, 1, 0, 1], dtype=np.int16)
        n_candidates = np.array([2, 2, 2, 2, 2, 2], dtype=np.int16)
        cand_ptr = np.array([0, 2, 4, 6, 8, 10, 12], dtype=np.int64)
        cand_ids = np.array([10, 20, 21, 10, 11, 22, 23, 11, 12, 24, 25, 12], dtype=np.int32)
        polarity_sign = np.ones(6, dtype=np.int8)
        n_peaks = np.full(6, 3, dtype=np.uint8)
        peak_ptr = np.arange(0, 21, 3, dtype=np.int64)
        peak_mz = np.linspace(50.0, 200.0, 18, dtype=np.float32)
        peak_int = np.full(18, 1.0 / 3.0, dtype=np.float32)
        frag_ptr = np.zeros(30, dtype=np.int64)
        frag_masses = np.zeros(0, dtype=np.float32)
        fp_ptr = np.zeros(30, dtype=np.int64)
        fp_idx = np.zeros(0, dtype=np.uint16)
        fp_cnt = np.zeros(0, dtype=np.uint8)

    ms = _MockSplit()
    perm = build_other_molecule_derangement(ms, seed=42)
    truth_cids = np.array([ms.cand_ids[ms.cand_ptr[i] + ms.truth_index[i]] for i in range(ms.n_spectra)])
    assert np.all(truth_cids[perm] != truth_cids)

    torch.manual_seed(42)
    model = RerankerModel().eval()
    scores = predict_val_scores_no_spectrum(model, ms, torch.device("cpu"), batch_size=3, seed=42)
    assert scores.shape == (12,)
    assert np.all(np.isfinite(scores))

    swapped = predict_val_scores_no_spectrum(
        model, ms, torch.device("cpu"), batch_size=3, seed=42, recompute_match=True
    )
    assert swapped.shape == (12,)
    assert np.all(np.isfinite(swapped))


def test_random_order_mrr_matches_closed_form():
    assert random_order_mrr(np.array([1])) == 1.0
    assert abs(random_order_mrr(np.array([2, 4])) - (0.75 + (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4) / 2) < 1e-12
    top25 = sum(1.0 / k for k in range(1, 26))
    assert abs(random_order_mrr(np.array([50])) - top25 / 50) < 1e-12


def test_blind_truth_loss_is_scale_free_and_zero_for_average_truth():
    cmask = torch.ones((4, 5), dtype=torch.bool)
    cmask[3, 3:] = False
    targets = torch.zeros(4, dtype=torch.long)
    standout = torch.zeros((4, 5))
    standout[:, 0] = 1.0
    loss = blind_truth_loss([standout], cmask, targets)
    assert loss > 1.0
    assert torch.allclose(loss, blind_truth_loss([standout * 0.1], cmask, targets), rtol=1e-3)

    # Truth at every rank once: nothing to penalise.
    full = torch.ones((8, 8), dtype=torch.bool)
    ladder = torch.arange(8, dtype=torch.float32).repeat(8, 1)
    assert blind_truth_loss([ladder], full, torch.arange(8)) < 0.03

    # Truth always first or last, with harmless z-score moments: the rank term catches it.
    two_ends = torch.tensor([[1.1, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]] * 4)
    two_ends = torch.cat([two_ends, -two_ends])
    assert blind_truth_loss([two_ends], full, torch.zeros(8, dtype=torch.long)) > 0.2
