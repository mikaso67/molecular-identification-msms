import numpy as np
import polars as pl

from src.candidates import CandidatePool
from src.inference import fill_short_list, nearest_by_mass, query_molecule_masses, rank_with_analogs, submission_problems

STRUCTURES = pl.DataFrame({
    "inchikey14": [f"K{i}" for i in range(6)],
    "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"],
    "exact_mass": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
})


def test_unknown_adduct_falls_back_to_the_default_of_the_mode():
    spectra = pl.DataFrame({
        "molecule_id": ["m", "m", "n"],
        "precursor_mz": [101.007276, 98.992724, 100.0],
        "adduct": ["[M+H]+", "[M+Xe]-", "[M+Xe]+"],
        "ionization_mode": ["positive", "negative", "positive"],
    })
    masses = dict(query_molecule_masses(spectra).iter_rows())
    assert abs(masses["m"] - 100.0) < 1e-6
    assert abs(masses["n"] - (100.0 - 1.007276)) < 1e-6


def test_nearest_by_mass_returns_the_closest_structures_in_order():
    pool = CandidatePool(STRUCTURES)
    assert pool.keys[nearest_by_mass(pool, 33.0, 3)].tolist() == ["K2", "K3", "K1"]


def test_nearest_by_mass_returns_everything_if_the_pool_is_small():
    pool = CandidatePool(STRUCTURES)
    assert len(nearest_by_mass(pool, 1000.0, 25)) == 6


SAMPLE = pl.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO", "CCO"]})


def test_valid_submission_has_no_problem():
    assert submission_problems(pl.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO;CC", "C"]}), SAMPLE) == []


def test_submission_problems_are_reported():
    wrong_order = pl.DataFrame({"molecule_id": ["b", "a"], "smiles": ["C", "C"]})
    assert submission_problems(wrong_order, SAMPLE)
    too_long = pl.DataFrame({"molecule_id": ["a", "b"], "smiles": [";".join(["C"] * 26), "C"]})
    assert "a: 26 SMILES" in submission_problems(too_long, SAMPLE)
    unparsable = pl.DataFrame({"molecule_id": ["a", "b"], "smiles": ["C((", ""]})
    problems = submission_problems(unparsable, SAMPLE)
    assert "a: 1 unparsable SMILES" in problems and "b: 0 SMILES" in problems


def close_masses_pool() -> CandidatePool:
    masses = [100.0, 100.0 + 5e-4, 100.0 + 2e-3, 100.0 + 2.5e-3, 100.0 + 4e-3, 150.0]
    return CandidatePool(pl.DataFrame({
        "inchikey14": [f"K{i}" for i in range(6)], "smiles": ["C"] * 6, "exact_mass": masses,
    }))


def test_fill_short_list_keeps_the_order_and_adds_the_30_ppm_window_then_the_nearest_masses():
    pool = close_masses_pool()
    window = pool.window(100.0, 10.0)
    assert pool.keys[window].tolist() == ["K0", "K1"]
    ranked = window[::-1]
    filled = fill_short_list(pool, 100.0, ranked, k=5)
    assert pool.keys[filled].tolist() == ["K1", "K0", "K2", "K3", "K4"]
    assert pool.keys[fill_short_list(pool, 100.0, ranked, k=6)].tolist() == ["K1", "K0", "K2", "K3", "K4", "K5"]


def test_rank_with_analogs_puts_the_library_match_first_then_the_analog_score():
    pool = close_masses_pool()
    window = pool.window(100.0, 50.0)
    library = np.array([-1.0, -1.0, 0.9, -1.0, -1.0])
    analog = np.array([0.2, 0.7, 0.1, 0.1, 0.3])
    ranked = rank_with_analogs(pool, 100.0, window, library, analog, k=5)
    assert pool.keys[ranked].tolist() == ["K2", "K1", "K4", "K0", "K3"]

