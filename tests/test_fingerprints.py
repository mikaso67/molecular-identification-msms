import numpy as np

from src.fingerprints import (
    compute_fingerprint,
    compute_fingerprints_parallel,
    compute_packed_fingerprint,
    unpack_fingerprints,
)

ETHANOL = "CCO"
ALANINE = "CC(N)C(=O)O"


def test_fingerprint_shape_and_bits():
    fp = compute_fingerprint(ETHANOL)
    assert fp.shape == (2048,)
    assert fp.dtype == np.uint8
    assert set(np.unique(fp)).issubset({0, 1})
    assert fp.sum() > 0


def test_packed_fingerprint_and_unpack():
    packed = compute_packed_fingerprint(ETHANOL)
    assert packed.shape == (256,)
    assert packed.dtype == np.uint8

    unpacked = unpack_fingerprints(packed)
    expected = compute_fingerprint(ETHANOL)
    assert np.array_equal(unpacked, expected)


def test_two_small_molecules_differ():
    fp_eth = compute_fingerprint(ETHANOL)
    fp_ala = compute_fingerprint(ALANINE)
    assert not np.array_equal(fp_eth, fp_ala)
    assert np.bitwise_xor(fp_eth, fp_ala).sum() > 0


def test_empty_or_invalid_smiles():
    empty_fp = compute_fingerprint("")
    assert empty_fp.shape == (2048,)
    assert empty_fp.sum() == 0

    invalid_fp = compute_fingerprint("INVALID_SMILES_123")
    assert invalid_fp.shape == (2048,)
    assert invalid_fp.sum() == 0


def test_parallel_matches_serial():
    smiles = [ETHANOL, ALANINE, "c1ccccc1", ""]
    packed = compute_fingerprints_parallel(smiles, n_workers=1)
    assert packed.shape == (4, 256)
    assert np.array_equal(packed[0], compute_packed_fingerprint(ETHANOL))
    assert np.array_equal(packed[1], compute_packed_fingerprint(ALANINE))
