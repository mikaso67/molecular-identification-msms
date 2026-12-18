import numpy as np
import polars as pl
import torch

from src.fp_model import (
    INPUT_DIM,
    NUM_META_FEATURES,
    NUM_PEAK_BINS,
    SpectrumMLP,
    bernoulli_log_likelihood,
    bin_peaks_batch,
    extract_metadata_features,
    soft_tanimoto,
)


def test_spectrum_mlp_shapes():
    model = SpectrumMLP(in_features=INPUT_DIM, hidden_dim=64, out_features=2048, dropout=0.2)
    x = torch.randn(4, INPUT_DIM)
    logits = model(x)
    assert logits.shape == (4, 2048)

    probs = model.predict_proba(x)
    assert probs.shape == (4, 2048)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_bin_peaks_batch():
    offsets = np.array([0, 2, 4], dtype=np.int64)
    mz = np.array([10.05, 50.15, 100.25, 100.28], dtype=np.float32)
    intensity = np.array([0.5, 0.8, 0.3, 0.9], dtype=np.float32)

    batch_indices = np.array([0, 1], dtype=np.int64)
    out = np.zeros((2, NUM_PEAK_BINS), dtype=np.float32)

    bin_peaks_batch(offsets, mz, intensity, batch_indices, out)

    # 10.05 -> bin 100
    assert abs(out[0, 100] - 0.5) < 1e-5
    # 50.15 -> bin 501
    assert abs(out[0, 501] - 0.8) < 1e-5
    # 100.25 and 100.28 both in bin 1002 -> max intensity is 0.9
    assert abs(out[1, 1002] - 0.9) < 1e-5
    # empty bins are 0
    assert out[0, 0] == 0.0


def test_soft_tanimoto():
    # Identical binary vectors
    p = np.array([1.0, 1.0, 0.0, 0.0])
    b = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    sim = soft_tanimoto(p, b)
    assert abs(sim[0] - 1.0) < 1e-6
    assert abs(sim[1] - 0.0) < 1e-6

    # Fractional probabilities
    p = np.array([0.5, 0.5])
    b = np.array([[1.0, 1.0]])
    # dot = 1.0, sum_p = 1.0, sum_b = 2.0, denom = 1.0 + 2.0 - 1.0 = 2.0 -> 0.5
    assert abs(soft_tanimoto(p, b)[0] - 0.5) < 1e-6


def test_bernoulli_log_likelihood():
    p = np.array([0.9, 0.1])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    ll = bernoulli_log_likelihood(p, b)
    assert ll[0] > ll[1]


def test_extract_metadata_features():
    df = pl.DataFrame({
        "precursor_mz": [101.007276, 200.0],
        "adduct": ["[M+H]+", "[Unknown]+"],
        "ionization_mode": ["positive", "negative"],
        "instrument_type": ["timsTOF", "Orbitrap"],
        "collision_energy_ev": [[20.0, 40.0], None],
    })

    meta = extract_metadata_features(df)
    assert meta.shape == (2, NUM_META_FEATURES)
    assert abs(meta[0, 0] - 100.0) < 1e-4  # [M+H]+ neutral mass
    assert meta[0, 1] == 1.0  # [M+H]+ one-hot
    assert meta[0, 9] == 1.0  # positive mode
    assert meta[0, 10] == 1.0  # timsTOF
    assert abs(meta[0, 11] - 30.0) < 1e-4  # mean CE (20+40)/2

    assert meta[1, 9] == 0.0  # negative mode
    assert meta[1, 10] == 0.0  # not timsTOF
    assert meta[1, 11] == -1.0  # missing CE -> -1.0


def test_candidate_fingerprint_alignment_matches_smiles():
    """Verify that pool_fingerprint_rows correctly aligns CandidatePool indices with pool_fps.npy (D-012)."""
    from pathlib import Path
    from src.analogs import pool_fingerprint_rows
    from src.candidates import CandidatePool
    from src.fingerprints import compute_fingerprint, unpack_fingerprints

    pool_path = Path("data/processed/candidate_pool.parquet")
    fps_path = Path("data/processed/pool_fps.npy")
    if not pool_path.exists() or not fps_path.exists():
        return

    pool_df = pl.read_parquet(pool_path)
    pool = CandidatePool(pool_df)
    pool_fps = np.load(fps_path)
    fp_rows = pool_fingerprint_rows(pool_df)

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(pool), size=50, replace=False)

    for idx in sample_indices:
        expected = compute_fingerprint(pool.smiles[idx])
        actual = unpack_fingerprints(pool_fps[fp_rows[idx]])
        assert np.array_equal(actual, expected)


def test_predict_molecules():
    """Verify predict_molecules returns mean bit probabilities of shape (2048,) for molecules."""
    from pathlib import Path
    from src.fp_model import predict_molecules

    model_path = Path("models/fp_model_best.pt")
    if not model_path.exists():
        model_path = Path("models/fp_model.pt")
    if not model_path.exists():
        return

    queries_path = Path("data/processed/validation_queries.parquet")
    if not queries_path.exists():
        return

    queries = pl.read_parquet(queries_path)
    # Pick first 2 molecules
    sample_mols = queries["molecule_id"].unique()[:2].to_list()
    query_rows_by_mol = {
        mid: queries.filter(pl.col("molecule_id") == mid)["row_idx"].to_list()
        for mid in sample_mols
    }

    preds = predict_molecules(model_path, query_rows_by_mol)
    assert len(preds) == 2
    for mid in sample_mols:
        assert mid in preds
        arr = preds[mid]
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (2048,)
        assert arr.dtype == np.float32
        assert (arr >= 0.0).all() and (arr <= 1.0).all()


