import numpy as np
import polars as pl
import pytest

from src.candidates import CandidatePool
from src.library_search import LibrarySearch, ReferenceIndex, hybrid_order, library_analog_order
from src.spectra import COSINE, ENTROPY, clean_spectrum

PEAKS = [
    ([100.0, 150.0, 220.0], [1.0, 0.4, 0.2]),   # row 0: query of molecule A
    ([100.0, 150.0, 220.0], [1.0, 0.4, 0.2]),   # row 1: another spectrum of A, same peaks
    ([100.0, 150.0, 221.0], [1.0, 0.4, 0.2]),   # row 2: spectrum of B, close to the query
    ([300.0, 310.0], [1.0, 0.5]),               # row 3: spectrum of C, unrelated
    ([100.0, 150.0, 220.0], [1.0, 0.4, 0.2]),   # row 4: spectrum of B in negative mode
]
KEYS = ["A", "A", "B", "C", "B"]
MODES = ["positive", "positive", "positive", "positive", "negative"]


def make_store():
    cleaned = [clean_spectrum(np.array(mz), np.array(i), 1000.0) for mz, i in PEAKS]
    lengths = [len(mz) for mz, _ in cleaned]
    return {
        "mz": np.concatenate([mz for mz, _ in cleaned]),
        "intensity": np.concatenate([i for _, i in cleaned]),
        "offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
    }


def make_search():
    structures = pl.DataFrame({
        "inchikey14": ["A", "B", "C", "D"],
        "smiles": ["a", "b", "c", "d"],
        "exact_mass": [200.0, 200.0001, 200.0002, 200.0003],
    })
    pool = CandidatePool(structures)
    index = ReferenceIndex(pl.Series(KEYS), pl.Series(MODES))
    return LibrarySearch(make_store(), index, pool), pool


def scores(search, pool, query_rows, allowed, kind):
    window = pool.window(200.0)
    return dict(zip(pool.keys[window], search.candidate_scores(window, np.array(query_rows), allowed, kind)))


@pytest.mark.parametrize("kind", [COSINE, ENTROPY])
def test_scores_follow_spectral_similarity(kind):
    search, pool = make_search()
    allowed = np.array([False, True, True, True, True])
    result = scores(search, pool, [0], allowed, kind)
    assert result["A"] == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < result["B"] < result["A"]
    assert result["C"] == 0.0
    assert result["D"] == -1.0


def test_hidden_reference_spectra_are_not_used():
    search, pool = make_search()
    allowed = np.array([False, False, True, True, True])
    assert scores(search, pool, [0], allowed, COSINE)["A"] == -1.0


def test_only_references_with_the_same_ionization_mode_count():
    search, pool = make_search()
    only_negative_b = np.array([False, False, False, False, True])
    assert scores(search, pool, [0], only_negative_b, COSINE)["B"] == -1.0


def test_candidate_score_is_the_max_over_query_spectra():
    search, pool = make_search()
    allowed = np.array([False, False, True, True, True])
    both = scores(search, pool, [0, 3], allowed, COSINE)
    assert both["C"] == pytest.approx(1.0, abs=1e-5)
    assert both["B"] == scores(search, pool, [0], allowed, COSINE)["B"]


def test_rank_orders_by_score_then_by_mass_error():
    search, pool = make_search()
    allowed = np.array([False, True, True, True, True])
    assert pool.keys[search.rank(200.0001, np.array([0]), allowed, COSINE)].tolist() == ["A", "B", "C", "D"]
    no_reference = np.zeros(5, dtype=bool)
    assert pool.keys[search.rank(200.0003, np.array([0]), no_reference, COSINE)].tolist() == ["D", "C", "B", "A"]


def test_hybrid_order_moves_only_candidates_at_or_above_the_threshold_first():
    scores = np.array([0.69, 0.71, -1.0, 0.7])
    errors = np.array([1e-4, 4e-4, 2e-4, 3e-4])
    keys = np.array(["A", "B", "C", "D"])
    assert hybrid_order(scores, errors, keys, 0.7).tolist() == [1, 3, 0, 2]


def test_hybrid_order_breaks_ties_by_mass_error_then_key():
    scores = np.array([0.8, 0.8, 0.1, 0.1])
    errors = np.array([2e-4, -1e-4, 1e-4, 1e-4])
    keys = np.array(["D", "C", "B", "A"])
    assert hybrid_order(scores, errors, keys, 0.7).tolist() == [1, 0, 3, 2]


def test_rank_hybrid_on_a_toy_pool():
    search, pool = make_search()
    allowed = np.array([False, False, True, True, True])
    window, values = search.entropy_scores(200.0, np.array([0]), allowed)
    by_key = dict(zip(pool.keys[window], values))
    assert 0.0 < by_key["B"] < 1.0 and by_key["C"] == 0.0 and by_key["A"] == -1.0
    low = pool.keys[search.rank_hybrid(200.0, window, values, threshold=by_key["B"] - 0.01)].tolist()
    assert low == ["B", "A", "C", "D"]
    high = pool.keys[search.rank_hybrid(200.0, window, values, threshold=by_key["B"] + 0.01)].tolist()
    assert high == ["A", "B", "C", "D"]


def test_library_analog_order_puts_library_matches_first_then_analog_score():
    library = np.array([-1.0, 0.8, 0.75, -1.0, 0.2])
    analog = np.array([0.3, 0.1, 0.1, 0.6, 0.5])
    errors = np.zeros(5)
    keys = np.array(["a", "b", "c", "d", "e"])
    assert library_analog_order(library, analog, errors, keys, 0.7).tolist() == [1, 2, 3, 4, 0]


def test_library_analog_order_breaks_ties_by_mass_error_then_key():
    library = np.full(4, -1.0)
    analog = np.array([0.5, 0.5, 0.5, 0.9])
    errors = np.array([0.003, -0.001, 0.001, 0.5])
    keys = np.array(["a", "b", "c", "d"])
    assert library_analog_order(library, analog, errors, keys, 0.7).tolist() == [3, 1, 2, 0]

