from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem

from src import rich_fp as rf
from src.fp_model import bernoulli_log_likelihood
from src.fp_transformer import SpectrumTransformer, extract_metadata_features

PROCESSED = Path("data/processed")
KEPT_PATH = PROCESSED / "t046_kept_bit_indices.npy"
INDEX_PATH = Path("data/external/pubchem_own")
SMILES = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "", "C(", "CCN(CC)CC"]


@pytest.fixture(scope="module")
def kept():
    return np.sort(np.random.default_rng(42).choice(rf.RAW_DIM, 500, replace=False))


def test_raw_dimension_is_the_sum_of_the_five_components():
    assert rf.RAW_DIM == 2048 * 4 + 167 == 8359


def test_raw_bits_use_the_layout_of_the_build_script(kept):
    fingerprinter = rf.RichFingerprinter(kept)
    molecule = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
    raw = fingerprinter.raw_bits(molecule)
    assert raw.shape == (rf.RAW_DIM,)
    assert raw[:2048].sum() > 0 and raw[2048:4096].sum() > 0
    assert raw[4096:6144].sum() > 0 and raw[6144:8192].sum() > 0 and raw[8192:].sum() > 0
    assert raw[8192] == 0  # MACCS key 0 is never set


def test_packed_keeps_the_masked_bits_and_zeroes_unparsable_rows(kept):
    fingerprinter = rf.RichFingerprinter(kept)
    packed = fingerprinter.packed(SMILES)
    assert packed.shape == (len(SMILES), 63) and packed.dtype == np.uint8
    for position in (0, 1, 2, 5):
        expected = fingerprinter.raw_bits(Chem.MolFromSmiles(SMILES[position]))[kept]
        assert np.array_equal(np.unpackbits(packed[position])[: len(kept)], expected)
    assert not packed[3].any() and not packed[4].any()


def test_log_likelihood_matches_the_reference_formula_and_the_chunk_size(kept):
    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, (11, 63), dtype=np.uint8)
    probs = rng.uniform(0, 1, len(kept)).astype(np.float32)
    bits = np.unpackbits(packed, axis=1)[:, : len(kept)].astype(np.float32)
    expected = bernoulli_log_likelihood(probs, bits)
    assert rf.rich_log_likelihood(probs, packed) == pytest.approx(expected, rel=1e-5)
    assert rf.rich_log_likelihood(probs, packed, chunk=3) == pytest.approx(expected, rel=1e-5)
    assert rf.rich_log_likelihood(probs, packed[:0]).shape == (0,)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(42)
    path = tmp_path_factory.mktemp("rich") / "rich.pt"
    torch.save(SpectrumTransformer(out_features=40).state_dict(), path)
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


def test_spectrum_probabilities_are_probabilities_and_independent_of_the_batch_size(checkpoint, spectra):
    store, meta = spectra
    model = rf.load_rich_model(checkpoint, 40)
    mzs, features = extract_metadata_features(meta)
    rows = np.array([3, 0, 2, 1])
    whole = rf.spectrum_probabilities(model, rows, store, mzs, features, batch_size=4)
    split = rf.spectrum_probabilities(model, rows, store, mzs, features, batch_size=1)
    assert whole.shape == (4, 40) and whole.min() >= 0 and whole.max() <= 1
    assert split == pytest.approx(whole, abs=1e-5)


def test_molecule_probabilities_are_the_mean_over_the_spectra(checkpoint, spectra):
    store, meta = spectra
    model = rf.load_rich_model(checkpoint, 40)
    mzs, features = extract_metadata_features(meta)
    each = rf.spectrum_probabilities(model, np.arange(4), store, mzs, features)
    result = rf.molecule_probabilities(checkpoint, np.arange(40), {"a": np.array([0, 1]), "b": np.array([3])}, store, meta, device="cpu")
    assert result["a"] == pytest.approx(each[[0, 1]].mean(axis=0), abs=1e-5)
    assert result["b"] == pytest.approx(each[3], abs=1e-5)


@pytest.mark.skipif(not (KEPT_PATH.exists() and INDEX_PATH.exists() and (PROCESSED / "t046_window_cache").exists()), reason="needs the T-046 caches")
def test_fingerprints_equal_the_t046_cache_on_20_candidates():
    from src.pubchem_index import load_index

    index = load_index(INDEX_PATH)
    fingerprinter = rf.RichFingerprinter(np.load(KEPT_PATH))
    checked = 0
    for path in sorted((PROCESSED / "t046_window_cache").glob("*.npz"))[:3]:
        rows = np.load(PROCESSED / "t029_cache" / path.name)["rows"][:7]
        cached = np.load(path)["fps"][:7]
        packed = fingerprinter.packed([index.smiles_at(int(row)) for row in rows])
        assert np.array_equal(packed, cached)
        checked += len(rows)
    assert checked >= 20
