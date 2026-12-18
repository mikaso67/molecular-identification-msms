import numpy as np
import polars as pl
import pytest
import torch

from src import contrastive as ct
from src.fp_transformer import extract_metadata_features


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(42)
    path = tmp_path_factory.mktemp("model") / "contrastive.pt"
    torch.save(ct.ContrastiveRanker().state_dict(), path)
    return path


@pytest.fixture(scope="module")
def spectra():
    rng = np.random.default_rng(42)
    sizes = [5, 12, 3, 8]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    store = {
        "mz": rng.uniform(50, 400, offsets[-1]).astype(np.float32),
        "intensity": rng.uniform(0.01, 1, offsets[-1]).astype(np.float32),
        "offsets": offsets,
    }
    meta = pl.DataFrame({
        "precursor_mz": [301.1, 301.1, 455.2, 212.0],
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M+Na]+"],
        "ionization_mode": ["positive", "positive", "negative", "positive"],
        "instrument_type": ["timsTOF", "QTOF", None, "QTOF"],
        "collision_energy_ev": [[20.0], [30.0, 40.0], None, [10.0]],
    })
    return store, meta


def test_state_dict_keys_match_the_training_script():
    from scripts.t038_train import ContrastiveRanker as Trained

    mine = ct.ContrastiveRanker().state_dict()
    trained = Trained().state_dict()
    assert mine.keys() == trained.keys()
    assert all(mine[key].shape == trained[key].shape for key in mine)


def test_load_ranker_is_in_eval_mode_and_reproduces_the_weights(checkpoint):
    model = ct.load_ranker(checkpoint)
    saved = torch.load(checkpoint)
    assert not model.training
    assert all(torch.equal(model.state_dict()[key], saved[key]) for key in saved)


def test_encode_structure_gives_unit_vectors(checkpoint):
    model = ct.load_ranker(checkpoint)
    counts = torch.randint(0, 5, (7, 2048)).float()
    with torch.no_grad():
        embedded = model.encode_structure((counts > 0).float(), torch.log1p(counts))
    assert embedded.shape == (7, 256)
    assert torch.linalg.norm(embedded, dim=1) == pytest.approx(1.0, abs=1e-5)


def test_spectrum_embeddings_are_unit_vectors_and_independent_of_the_batch_size(checkpoint, spectra):
    store, meta = spectra
    model = ct.load_ranker(checkpoint)
    mzs, features = extract_metadata_features(meta)
    rows = np.array([3, 0, 2, 1])
    whole = ct.spectrum_embeddings(model, rows, store, mzs, features, batch_size=4)
    split = ct.spectrum_embeddings(model, rows, store, mzs, features, batch_size=1)
    assert np.linalg.norm(whole, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert split == pytest.approx(whole, abs=1e-5)


def test_molecule_embedding_is_the_normalized_mean_of_its_spectra(checkpoint, spectra):
    store, meta = spectra
    model = ct.load_ranker(checkpoint)
    mzs, features = extract_metadata_features(meta)
    rows_by_molecule = {"a": np.array([0, 1]), "b": np.array([3])}
    result = ct.molecule_embeddings(checkpoint, rows_by_molecule, store, meta, device="cpu")
    each = ct.spectrum_embeddings(model, np.arange(4), store, mzs, features)
    mean = each[[0, 1]].mean(axis=0)
    assert result["a"] == pytest.approx(mean / np.linalg.norm(mean), abs=1e-5)
    assert result["b"] == pytest.approx(each[3], abs=1e-5)
    assert np.linalg.norm(result["a"]) == pytest.approx(1.0, abs=1e-5)


def test_scores_are_the_cosine_with_the_structure_embedding(checkpoint):
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 4, (9, 2048)).astype(np.uint8) * (rng.random((9, 2048)) < 0.03)
    query = rng.normal(size=256).astype(np.float32)
    query /= np.linalg.norm(query)
    scorer = ct.StructureScorer(checkpoint, device="cpu")
    scores = scorer.scores(query, counts)
    tensor = torch.from_numpy(counts.astype(np.float32))
    with torch.no_grad():
        expected = scorer.model.encode_structure((tensor > 0).float(), torch.log1p(tensor)).numpy() @ query
    assert scores.dtype == np.float32
    assert scores == pytest.approx(expected, abs=1e-6)
    assert np.abs(scores).max() <= 1.0 + 1e-6


def test_scores_do_not_depend_on_the_chunk_size(checkpoint):
    rng = np.random.default_rng(2)
    counts = (rng.random((10, 2048)) < 0.03).astype(np.uint8)
    query = np.ones(256, dtype=np.float32) / 16
    scorer = ct.StructureScorer(checkpoint, device="cpu")
    assert scorer.scores(query, counts, chunk=3) == pytest.approx(scorer.scores(query, counts, chunk=100), abs=1e-5)


def test_scores_of_an_empty_window(checkpoint):
    scorer = ct.StructureScorer(checkpoint, device="cpu")
    assert scorer.scores(np.zeros(256, np.float32), np.zeros((0, 2048), np.uint8)).shape == (0,)
