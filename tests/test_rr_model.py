"""Targeted unit tests for src/rr_model.py."""

import numpy as np
import pytest
import torch

from src.rr_model import (
    D_MODEL,
    FP_DIM,
    MAX_PEAKS,
    RerankerModel,
    compute_mrr_metrics,
    compute_peak_fragment_indicators,
    freeze_rerank_order,
    load_model_bundle,
    prepare_cpu_batch_from_smiles,
    save_model_bundle,
    z_scores_1d,
)


def _synthetic_inputs(batch_size: int = 2, n_cands: int = 5, n_peaks: int = 12, n_frags: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    peak_mz = torch.from_numpy(np.sort(rng.uniform(50.0, 400.0, (batch_size, n_peaks)), axis=-1).astype(np.float32))
    peak_int = torch.from_numpy(rng.uniform(0.01, 0.5, (batch_size, n_peaks)).astype(np.float32))
    peak_int = peak_int / peak_int.sum(dim=-1, keepdim=True)
    peak_mask = torch.ones((batch_size, n_peaks), dtype=torch.bool)
    peak_mask[:, -2:] = False
    fp_counts = torch.from_numpy(rng.integers(0, 6, (batch_size, n_cands, FP_DIM)).astype(np.uint8))
    base_score = torch.from_numpy(rng.uniform(0.0, 1.0, (batch_size, n_cands)).astype(np.float32))
    frag_mz = torch.from_numpy(np.sort(rng.uniform(40.0, 420.0, (batch_size, n_cands, n_frags)), axis=-1).astype(np.float32))
    frag_mask = torch.ones((batch_size, n_cands, n_frags), dtype=torch.bool)
    frag_mask[0, -1, :] = False  # edge case: candidate with 0 fragments
    return peak_mz, peak_int, peak_mask, fp_counts, base_score, frag_mz, frag_mask


def test_model_output_shapes_and_packed_parity():
    torch.manual_seed(42)
    model = RerankerModel().eval()
    peak_mz, peak_int, peak_mask, fp_counts, base_score, frag_mz, frag_mask = _synthetic_inputs(
        batch_size=2, n_cands=6, n_peaks=MAX_PEAKS, n_frags=10
    )

    with torch.no_grad():
        spec_emb, peak_hidden = model.spectrum_encoder(peak_mz, peak_int, peak_mask)
        assert spec_emb.shape == (2, D_MODEL)
        assert peak_hidden.shape == (2, MAX_PEAKS, D_MODEL)

        scores_padded = model(peak_mz, peak_int, peak_mask, fp_counts, base_score, frag_mz, frag_mask)
        assert scores_padded.shape == (2, 6)
        assert torch.isfinite(scores_padded).all()

        indicators = compute_peak_fragment_indicators(peak_mz, peak_mask, frag_mz, frag_mask)
        assert indicators.shape == (2, 6, MAX_PEAKS, 3)

        flat_frags = []
        flat_cidx = []
        f_flat = frag_mz.reshape(12, 10)
        m_flat = frag_mask.reshape(12, 10)
        for ci in range(12):
            valid = f_flat[ci][m_flat[ci]]
            flat_frags.append(valid)
            flat_cidx.append(torch.full((len(valid),), ci, dtype=torch.long))
        scores_packed = model(
            peak_mz,
            peak_int,
            peak_mask,
            fp_counts,
            base_score,
            torch.cat(flat_frags),
            cand_idx=torch.cat(flat_cidx),
            indicators=indicators,
        )
        assert torch.allclose(scores_padded, scores_packed, atol=1e-5)


def test_determinism_with_seed():
    inputs = _synthetic_inputs(batch_size=2, n_cands=4, n_peaks=20, n_frags=7)

    torch.manual_seed(42)
    m1 = RerankerModel().eval()
    with torch.no_grad():
        out1 = m1(*inputs)

    torch.manual_seed(42)
    m2 = RerankerModel().eval()
    with torch.no_grad():
        out2 = m2(*inputs)
        out2_repeat = m2(*inputs)

    assert torch.equal(out1, out2)
    assert torch.equal(out2, out2_repeat)


def test_centered_path_has_no_candidate_prior():
    torch.manual_seed(42)
    model = RerankerModel({"cand_path": "centered"}).eval()
    peak_mz, peak_int, peak_mask, fp_counts, _, frag_mz, frag_mask = _synthetic_inputs(
        batch_size=16, n_cands=5, n_peaks=20, n_frags=7
    )
    # Same candidate list for every spectrum, no matching evidence.
    fp_counts = fp_counts[:1].expand(16, -1, -1)
    frag_mz = frag_mz[1:2].expand(16, -1, -1)
    frag_mask = frag_mask[1:2].expand(16, -1, -1)
    base = torch.zeros((16, 5))
    indicators = torch.zeros((16, 5, 20, 3))

    with torch.no_grad():
        spec_emb, _ = model.spectrum_encoder(peak_mz, peak_int, peak_mask)
        model.interaction.center.running_mean.copy_(model.interaction.spec_proj(spec_emb).mean(dim=0))
        scores = model(peak_mz, peak_int, peak_mask, fp_counts, base, frag_mz, frag_mask, indicators=indicators)

    within_list = scores - scores.mean(dim=1, keepdim=True)
    assert within_list.abs().max() > 1e-3
    assert within_list.mean(dim=0).abs().max() < 1e-5


def test_centered_path_training_step_and_bundle(tmp_path):
    torch.manual_seed(42)
    model = RerankerModel({"cand_path": "centered"})
    inputs = _synthetic_inputs(batch_size=4, n_cands=5, n_peaks=20, n_frags=7)
    model.train()
    loss = torch.nn.functional.cross_entropy(model(*inputs), torch.zeros(4, dtype=torch.long))
    loss.backward()
    assert model.interaction.center.running_mean.abs().sum() > 0
    assert not hasattr(RerankerModel(), "interaction")

    model.eval()
    save_model_bundle(model, tmp_path)
    loaded = load_model_bundle(tmp_path, device="cpu")
    with torch.no_grad():
        assert torch.allclose(model(*inputs), loaded(*inputs), atol=1e-6)
        single = tuple(t[:1] for t in inputs)
        assert torch.allclose(model(*single), model(*inputs)[:1], atol=1e-5)


def test_peak_matching_simple_case():
    peak_mz = torch.tensor([[100.000, 150.000, 200.000, 250.000]], dtype=torch.float32)
    peak_int = torch.tensor([[0.50, 0.30, 0.20, 0.00]], dtype=torch.float32)
    peak_mask = torch.tensor([[True, True, True, False]], dtype=torch.bool)

    # Candidate 0: 100.003 (<0.005), 150.008 (<0.01), 200.015 (<0.02), 250.000 (masked peak)
    # Candidate 1: 120.000 (matches nothing)
    frag_mz = torch.tensor(
        [
            [
                [100.003, 150.008, 200.015, 250.000],
                [120.000, 0.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    frag_mask = torch.tensor(
        [
            [
                [True, True, True, True],
                [True, False, False, False],
            ]
        ],
        dtype=torch.bool,
    )

    inds = compute_peak_fragment_indicators(peak_mz, peak_mask, frag_mz, frag_mask)
    expected_c0 = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert torch.equal(inds[0, 0], expected_c0)
    assert torch.equal(inds[0, 1], torch.zeros((4, 3)))

    weighted = (inds * peak_int.unsqueeze(1).unsqueeze(-1)).sum(dim=2)
    assert weighted[0, 0].tolist() == pytest.approx([0.50, 0.80, 1.00], abs=1e-6)
    assert weighted[0, 1].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_freeze_zscores_metrics_and_bundle_roundtrip(tmp_path):
    base_scores = np.array([0.8, 0.6, 0.4, 0.2])
    model_scores = np.array([0.1, 0.9, 0.3, 0.7])
    in_train = np.array([True, False, True, False])
    # Baseline order: [0 (train), 1 (free), 2 (train), 3 (free)] -> free cands sorted by model: 1 (0.9) > 3 (0.7)
    order = freeze_rerank_order(base_scores, model_scores, in_train)
    assert order.tolist() == [0, 1, 2, 3]

    model_scores_flip = np.array([0.1, 0.2, 0.3, 0.9])
    order_flip = freeze_rerank_order(base_scores, model_scores_flip, in_train)
    assert order_flip.tolist() == [0, 3, 2, 1]

    zs = z_scores_1d(np.array([1.0, 2.0, 3.0]))
    assert zs == pytest.approx([-1.0, 0.0, 1.0], abs=1e-6)
    assert z_scores_1d(np.array([5.0, 5.0])).tolist() == [0.0, 0.0]

    metrics = compute_mrr_metrics(np.array([50, 10]), np.array([1, 2]), np.array([False, True]))
    assert metrics["mrr_25"] == pytest.approx(0.75, abs=1e-6)
    assert metrics["has_val_neg_in_train_true"]["mrr_25"] == pytest.approx(0.5, abs=1e-6)
    assert metrics["has_val_neg_in_train_false"]["mrr_25"] == pytest.approx(1.0, abs=1e-6)

    torch.manual_seed(42)
    model = RerankerModel().eval()
    bundle_dir = tmp_path / "rr_model"
    save_model_bundle(model, bundle_dir)
    loaded = load_model_bundle(bundle_dir, device="cpu")
    batch = prepare_cpu_batch_from_smiles(
        np.array([100.0, 150.0], dtype=np.float32),
        np.array([0.6, 0.4], dtype=np.float32),
        "positive",
        ["CCO", "c1ccccc1"],
    )
    with torch.no_grad():
        assert torch.allclose(model(**batch), loaded(**batch), atol=1e-6)
    assert "indicators" in batch
    assert batch["indicators"].shape == (1, 2, MAX_PEAKS, 3)
