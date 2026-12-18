"""Tests for external library building, parsing, deduplication, and verification."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.build_extlib import (
    build_compact_library,
    cosine_similarity,
    generate_selftest,
    parse_gnps_mgf,
    parse_massbank_msp,
    verify_library,
)


def test_cosine_similarity_identical():
    mz = np.array([100.0, 150.0, 200.0], dtype=np.float64)
    it = np.array([0.5, 1.0, 0.2], dtype=np.float64)
    cos, n = cosine_similarity(mz, it, mz, it)
    assert abs(cos - 1.0) < 1e-6
    assert n == 3


def test_cosine_similarity_empty():
    cos, n = cosine_similarity(np.array([]), np.array([]), np.array([100.0]), np.array([1.0]))
    assert cos == 0.0
    assert n == 0


def test_cosine_similarity_disjoint():
    m1 = np.array([100.0, 200.0], dtype=np.float64)
    i1 = np.array([1.0, 1.0], dtype=np.float64)
    m2 = np.array([105.0, 205.0], dtype=np.float64)
    i2 = np.array([1.0, 1.0], dtype=np.float64)
    cos, n = cosine_similarity(m1, i1, m2, i2, tol=0.01)
    assert cos == 0.0
    assert n == 0


def test_parse_gnps_mgf_filtering(tmp_path: Path):
    mgf_content = """BEGIN IONS
PEPMASS=250.123
IONMODE=Positive
SMILES=CC(=O)Oc1ccccc1C(=O)O
SPECTRUMID=TEST001
100.0 500
150.0 1000
200.0 300
END IONS

BEGIN IONS
PEPMASS=300.456
IONMODE=Negative
SMILES=CC(=O)Oc1ccccc1C(=O)O
SPECTRUMID=TEST002
120.0 500
160.0 1000
210.0 300
END IONS

BEGIN IONS
PEPMASS=100.0
IONMODE=Positive
SMILES=INVALID_SMILES
SPECTRUMID=TEST003
50.0 100
END IONS
"""
    mgf_path = tmp_path / "test.mgf"
    mgf_path.write_text(mgf_content, encoding="utf-8")

    from src.metric import structure_key
    aspirin_key = structure_key("CC(=O)Oc1ccccc1C(=O)O")
    train_keys = {aspirin_key}

    records = list(parse_gnps_mgf(mgf_path, train_keys=train_keys, train_raw_ik=set(), cache_dict={}))
    assert len(records) == 0

    records_no_filter = list(parse_gnps_mgf(mgf_path, train_keys=set(), train_raw_ik=set(), cache_dict={}))
    assert len(records_no_filter) == 2
    assert records_no_filter[0]["ionmode"] == 1
    assert records_no_filter[0]["prec"] == pytest.approx(250.123)
    assert records_no_filter[0]["key"] == aspirin_key
    assert records_no_filter[1]["ionmode"] == -1


def test_build_compact_library_dedup():
    records = [
        {"ionmode": 1, "prec": 200.0, "mz": [10.0, 20.0, 30.0], "it": [0.5, 1.0, 0.2], "key": "KEY1", "smiles_canonical": "C", "num_peaks": 3, "source": "gnps"},
        {"ionmode": 1, "prec": 200.0, "mz": [10.0, 20.0, 30.0, 40.0], "it": [0.5, 1.0, 0.2, 0.1], "key": "KEY1", "smiles_canonical": "C", "num_peaks": 4, "source": "gnps"},
        {"ionmode": 1, "prec": 200.0, "mz": [10.0, 20.0], "it": [0.5, 1.0], "key": "KEY1", "smiles_canonical": "C", "num_peaks": 2, "source": "gnps"},
        {"ionmode": -1, "prec": 150.0, "mz": [5.0, 15.0, 25.0], "it": [0.5, 1.0, 0.2], "key": "KEY2", "smiles_canonical": "CC", "num_peaks": 3, "source": "massbank"},
    ]
    df = build_compact_library(records, max_per_key_mode=1)
    assert len(df) == 2
    key1_row = df.filter(pl.col("key") == "KEY1").row(0, named=True)
    assert len(key1_row["mz"]) == 4
    assert df["prec"].to_list() == [150.0, 200.0]


def test_generate_selftest_and_verify(tmp_path: Path):
    records = [
        {"ionmode": 1, "prec": 180.063, "mz": [100.0, 120.0, 150.0, 180.0], "it": [0.3, 0.5, 1.0, 0.2], "key": "TESTKEY001", "smiles_canonical": "CC(=O)Oc1ccccc1C(=O)O"},
        {"ionmode": -1, "prec": 220.100, "mz": [80.0, 110.0, 160.0, 220.0], "it": [0.4, 1.0, 0.6, 0.1], "key": "TESTKEY002", "smiles_canonical": "c1ccccc1O"},
    ]
    df = pl.DataFrame(records)
    refs_path = tmp_path / "refs.parquet"
    df.write_parquet(refs_path)

    import hashlib
    h = hashlib.sha256(refs_path.read_bytes()).hexdigest()

    st = generate_selftest(df, num_cases=2)
    st_path = tmp_path / "selftest.json"
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)

    cfg = {
        "refs": "refs.parquet",
        "refs_sha256": h,
        "tau": 0.70,
        "k": 3,
        "lib_tau": 0.9,
        "selftest": "selftest.json",
    }
    cfg_path = tmp_path / "extlib_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    assert verify_library(tmp_path) is True
