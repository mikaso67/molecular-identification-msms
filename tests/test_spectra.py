import numpy as np
import polars as pl
import pytest

from src.spectra import (
    COSINE, ENTROPY, MAX_PEAKS, TOLERANCE, build_peak_store, clean_spectrum, cosine_similarity,
    entropy_similarity, load_peak_store, match_peaks, similarity,
)


def spectrum(mz, intensity):
    return clean_spectrum(np.array(mz, dtype=np.float64), np.array(intensity, dtype=np.float64), 1000.0)


def test_cleaning_drops_peaks_above_the_precursor():
    mz, _ = clean_spectrum(np.array([100.0, 200.4, 200.6]), np.array([1.0, 1.0, 1.0]), 200.0)
    assert mz.tolist() == pytest.approx([100.0, 200.4])


def test_cleaning_drops_peaks_under_one_percent_of_the_base_peak():
    mz, _ = spectrum([100.0, 200.0, 300.0], [1.0, 0.005, 0.5])
    assert mz.tolist() == pytest.approx([100.0, 300.0])


def test_cleaning_keeps_the_hundred_most_intense_peaks_sorted_by_mz():
    mz_in = np.arange(150, dtype=np.float64) + 100.0
    mz, _ = spectrum(mz_in, 1.0 + np.arange(150) / 1000.0)
    assert len(mz) == MAX_PEAKS
    assert mz.min() == 150.0 and np.all(np.diff(mz) > 0)


def test_cleaning_takes_the_square_root_and_normalises():
    _, inten = spectrum([100.0, 200.0], [1.0, 0.25])
    assert np.linalg.norm(inten) == pytest.approx(1.0, abs=1e-6)
    assert inten[1] / inten[0] == pytest.approx(0.5, abs=1e-6)


def test_cleaning_an_empty_spectrum_returns_no_peaks():
    mz, inten = clean_spectrum(np.array([500.0]), np.array([1.0]), 100.0)
    assert len(mz) == 0 and len(inten) == 0


@pytest.mark.parametrize("function", [cosine_similarity, entropy_similarity])
def test_identical_spectra_give_one(function):
    a = spectrum([100.0, 150.0, 220.0], [1.0, 0.4, 0.2])
    assert function(*a, *a, TOLERANCE) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("function", [cosine_similarity, entropy_similarity])
def test_spectra_without_shared_peak_give_zero(function):
    a = spectrum([100.0, 150.0], [1.0, 0.5])
    b = spectrum([101.0, 151.0], [1.0, 0.5])
    assert function(*a, *b, TOLERANCE) == 0.0


@pytest.mark.parametrize("function", [cosine_similarity, entropy_similarity])
def test_a_small_shift_still_matches_and_a_large_one_does_not(function):
    a = spectrum([100.0, 150.0], [1.0, 0.5])
    assert function(*a, *spectrum([100.005, 150.005], [1.0, 0.5]), TOLERANCE) == pytest.approx(1.0, abs=1e-5)
    assert function(*a, *spectrum([100.02, 150.02], [1.0, 0.5]), TOLERANCE) == 0.0


@pytest.mark.parametrize("function", [cosine_similarity, entropy_similarity])
def test_similarity_is_symmetric_and_between_zero_and_one(function):
    a = spectrum([100.0, 150.0, 220.0], [1.0, 0.4, 0.2])
    b = spectrum([100.0, 151.0, 220.005, 300.0], [0.5, 0.9, 0.3, 0.8])
    forward, backward = function(*a, *b, TOLERANCE), function(*b, *a, TOLERANCE)
    assert 0.0 < forward < 1.0
    assert forward == pytest.approx(backward, abs=1e-6)


def test_cosine_value_on_a_partial_overlap():
    a = spectrum([100.0, 200.0], [1.0, 1.0])
    b = spectrum([100.0, 300.0], [1.0, 1.0])
    assert cosine_similarity(*a, *b, TOLERANCE) == pytest.approx(0.5, abs=1e-5)


def test_each_peak_is_matched_at_most_once():
    a = spectrum([100.000, 100.008], [1.0, 1.0])
    b = spectrum([100.004], [1.0])
    ia, ib = match_peaks(*a, *b, TOLERANCE)
    assert len(ia) == 1 and len(ib) == 1


def test_similarity_dispatch():
    a = spectrum([100.0, 150.0], [1.0, 0.5])
    b = spectrum([100.0, 300.0], [1.0, 0.5])
    assert similarity(COSINE, *a, *b, TOLERANCE) == cosine_similarity(*a, *b, TOLERANCE)
    assert similarity(ENTROPY, *a, *b, TOLERANCE) == entropy_similarity(*a, *b, TOLERANCE)


def test_peak_store_round_trip(tmp_path):
    table = pl.DataFrame({
        "precursor_mz": [200.0, 300.0],
        "ms2_mzs": [[100.0, 150.0, 250.0], [120.0]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.9], [0.7]],
    })
    path = tmp_path / "train.parquet"
    table.write_parquet(path)
    built = build_peak_store(path, tmp_path / "out")
    loaded = load_peak_store(tmp_path / "out")
    assert loaded["offsets"].tolist() == [0, 2, 3] == built["offsets"].tolist()
    assert loaded["mz"].tolist() == pytest.approx([100.0, 150.0, 120.0])
    assert loaded["mz"].dtype == np.float32
