import polars as pl

from src.candidates import CandidatePool, molecule_masses, rank_by_mass

STRUCTURES = pl.DataFrame({
    "inchikey14": ["A", "B", "C", "D"],
    "smiles": ["a", "b", "c", "d"],
    "exact_mass": [100.0, 100.0005, 100.01, 200.0],
})


def test_window_keeps_only_close_masses():
    pool = CandidatePool(STRUCTURES)
    assert sorted(pool.keys[pool.window(100.0)]) == ["A", "B"]


def test_rank_by_mass_orders_by_distance():
    pool = CandidatePool(STRUCTURES)
    assert pool.smiles[rank_by_mass(pool, 100.0004)].tolist() == ["b", "a"]


def test_duplicate_match_keys_are_dropped():
    keys = pl.DataFrame({"inchikey14": ["A", "B", "C", "D"], "match_key": ["K1", "K1", "K2", "K3"]})
    pool = CandidatePool(STRUCTURES, keys)
    assert pool.smiles[rank_by_mass(pool, 100.0004)].tolist() == ["b"]


def test_molecule_mass_is_median_over_known_adducts():
    spectra = pl.DataFrame({
        "molecule_id": ["m", "m", "m"],
        "precursor_mz": [101.007276, 98.992724, 5.0],
        "adduct": ["[M+H]+", "[M-H]-", "[M+Xe]+"],
    })
    assert abs(molecule_masses(spectra)["mass"][0] - 100.0) < 1e-6


def test_build_pool_merges_without_duplicates():
    from src.build_pool import build_pool
    train = pl.DataFrame({"inchikey14": ["A", "B"], "smiles": ["a", "b"], "formula": ["X", "Y"], "exact_mass": [1.0, 2.0]})
    coconut = pl.DataFrame({"inchikey14": ["B", "C"], "smiles": ["b2", "c"], "formula": ["Y", "Z"], "exact_mass": [2.0, 3.0]})
    pool = build_pool(train, coconut)
    assert pool["inchikey14"].to_list() == ["A", "B", "C"]
    assert pool.filter(pl.col("inchikey14") == "B")["smiles"][0] == "b"
    assert pool["in_coconut"].to_list() == [False, True, True]
