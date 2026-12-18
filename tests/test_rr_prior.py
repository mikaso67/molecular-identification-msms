"""Targeted tests for the spectrum-free prior and its use in the reranker loss."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_rr import FrozenPrior, batch_truth_ranks, mrr_from_ranks  # noqa: E402
from scripts.train_rr_prior import formula_folds  # noqa: E402
from src.rr_model import FP_DIM, PriorModel, load_prior_bundle, save_model_bundle  # noqa: E402


def _candidates(batch_size: int = 3, n_cands: int = 4, n_frags: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    fp = torch.from_numpy(rng.integers(0, 6, (batch_size, n_cands, FP_DIM)).astype(np.uint8))
    frag = torch.from_numpy(np.sort(rng.uniform(40.0, 420.0, (batch_size, n_cands, n_frags)), axis=-1).astype(np.float32))
    return fp, frag


def _packed(frag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = frag.reshape(-1, frag.shape[-1])
    cand_idx = torch.arange(flat.shape[0]).repeat_interleave(flat.shape[1])
    return flat.reshape(-1), cand_idx


def test_prior_model_scores_candidates_alone_and_packed_matches_padded():
    torch.manual_seed(42)
    model = PriorModel().eval()
    fp, frag = _candidates()
    flat_mz, cand_idx = _packed(frag)
    with torch.no_grad():
        padded = model(fp, frag)
        packed = model(fp, flat_mz, cand_idx=cand_idx)
        moved = model(fp[[1, 0, 2]], frag[[1, 0, 2]])
    assert padded.shape == (3, 4)
    assert torch.allclose(padded, packed, atol=1e-5)
    # A candidate keeps its score whatever list it sits in.
    assert torch.allclose(moved[0], padded[1], atol=1e-6)


def test_batch_truth_ranks_handles_ties_and_padding():
    scores = torch.tensor([[1.0, 3.0, 2.0, 9.0], [2.0, 2.0, 2.0, 2.0], [0.0, 5.0, 1.0, 7.0]])
    cmask = torch.tensor([[True, True, True, False], [True, True, True, True], [True, True, True, True]])
    ranks = batch_truth_ranks(scores, cmask, torch.tensor([2, 2, 0]))
    assert ranks.tolist() == [2, 3, 4]
    assert abs(mrr_from_ranks(np.array([1, 2, 26])) - 0.5) < 1e-12


def test_formula_folds_keep_a_formula_in_one_fold(tmp_path):
    formulas = [f"F{i % 40:02d}" for i in range(400)]
    pl.DataFrame({"formula": formulas[:250]}).write_parquet(tmp_path / "part_000.parquet")
    pl.DataFrame({"formula": formulas[250:]}).write_parquet(tmp_path / "part_001.parquet")
    folds = formula_folds(tmp_path, n_folds=2)
    assert folds.shape == (400,)
    assert set(folds.tolist()) == {0, 1}
    assert all(len({int(folds[i]) for i in range(400) if formulas[i] == f}) == 1 for f in set(formulas))
    assert np.array_equal(folds, formula_folds(tmp_path, n_folds=2))


def test_frozen_prior_gives_each_list_its_held_out_fold(tmp_path):
    for fold in (0, 1):
        torch.manual_seed(fold)
        save_model_bundle(PriorModel().eval(), tmp_path / f"fold_{fold}")
    np.save(tmp_path / "train_spec_fold.npy", np.array([0, 1, 1, 0, 1], dtype=np.int8))
    prior = FrozenPrior(tmp_path, torch.device("cpu"))
    fp, frag = _candidates()
    flat_mz, cand_idx = _packed(frag)

    held_out = prior.held_out_logits(np.array([3, 1, 4]), fp, flat_mz, cand_idx)
    with torch.no_grad():
        per_fold = [load_prior_bundle(tmp_path / f"fold_{k}")(fp, flat_mz, cand_idx=cand_idx) for k in (0, 1)]
    assert torch.allclose(held_out[0], per_fold[0][0], atol=1e-6)
    assert torch.allclose(held_out[1], per_fold[1][1], atol=1e-6)
    assert torch.allclose(held_out[2], per_fold[1][2], atol=1e-6)
    assert torch.allclose(prior.mean_logits(fp, flat_mz, cand_idx), (per_fold[0] + per_fold[1]) / 2, atol=1e-6)
    assert not held_out.requires_grad
    assert not any(p.requires_grad for m in prior.models for p in m.parameters())


def test_prior_takes_the_gradient_off_what_it_already_explains():
    targets = torch.tensor([0, 1])
    model_logits = torch.zeros((2, 4), requires_grad=True)
    prior_logits = torch.full((2, 4), -8.0)
    prior_logits[0, 0] = 8.0
    prior_logits[1, 2] = 8.0
    loss = torch.nn.functional.cross_entropy(model_logits + prior_logits, targets, reduction="sum")
    loss.backward()
    # List 0: the prior already picks the truth, the model gets almost no signal.
    assert model_logits.grad[0].abs().max() < 1e-3
    # List 1: the prior is wrong, the model is pushed towards the truth.
    assert model_logits.grad[1, 1] < -0.9


class _FakeSplit:
    """Three train lists over five candidates; lists 0 and 2 are the same list."""

    n_spectra = 3
    cand_ptr = np.array([0, 2, 5, 7], dtype=np.int64)
    cand_ids = np.array([0, 1, 2, 3, 4, 0, 1], dtype=np.int32)
    polarity_sign = np.array([1, -1, 1], dtype=np.int8)
    frag_ptr = np.zeros(6, dtype=np.int64)


def test_prior_table_lookup_and_gap_detection(tmp_path):
    from scripts.train_rr import PRIOR_TABLE_NAME
    from scripts.train_rr_prior import missing_spectra, unique_list_spectra

    split = _FakeSplit()
    spec_fold = np.array([0, 1, 0], dtype=np.int8)
    assert unique_list_spectra(split, spec_fold).tolist() == [0, 1]

    table = np.full((5, 2, 2), np.nan, dtype=np.float32)
    table[[0, 1], 1, 0] = [0.5, -0.5]
    assert missing_spectra(split, spec_fold, table).tolist() == [1]
    table[[2, 3, 4], 0, 1] = [1.0, 2.0, 3.0]
    assert missing_spectra(split, spec_fold, table).tolist() == []

    for fold in (0, 1):
        save_model_bundle(PriorModel().eval(), tmp_path / f"fold_{fold}")
    np.save(tmp_path / "train_spec_fold.npy", spec_fold)
    np.save(tmp_path / PRIOR_TABLE_NAME, table)
    prior = FrozenPrior(tmp_path, torch.device("cpu"))
    logits = prior.table_logits(split, np.array([1, 2]), n_cols=3)
    assert logits.tolist() == [[1.0, 2.0, 3.0], [0.5, -0.5, 0.0]]
