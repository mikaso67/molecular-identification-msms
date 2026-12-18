import multiprocessing as mp
import time

import numpy as np
import polars as pl
import pandas as pd
import pytest
from rdkit import Chem

from src import class3_products as c3

ANISOLE_MASS = 108.057515


def test_every_operation_product_has_the_declared_formula_delta():
    examples = {
        "hydroxylation": "CCc1ccccc1", "O-methylation": "Oc1ccccc1", "N-methylation": "Nc1ccccc1", "demethylation": "COc1ccccc1",
        "dehydration": "CC(O)CC", "desaturation": "CCCC", "alcohol-oxidation": "CC(O)CC", "reduction": "CC=CC",
        "hexosylation": "Oc1ccccc1", "pentosylation": "Oc1ccccc1", "deoxyhexosylation": "Oc1ccccc1", "glucuronidation": "Oc1ccccc1",
        "hexose-loss": "c1ccccc1OC1OC(CO)C(O)C(O)C1O", "pentose-loss": "c1ccccc1OC1OCC(O)C(O)C1O",
        "deoxyhexose-loss": "c1ccccc1OC1OC(C)C(O)C(O)C1O", "glucuronide-loss": "c1ccccc1OC1OC(C(=O)O)C(O)C(O)C1O",
        "acetylation": "Oc1ccccc1", "sulfation": "Oc1ccccc1", "prenylation": "Oc1ccccc1",
    }
    assert set(examples) == set(c3.OPS) and len(c3.OPS) == 19
    for name, smiles in examples.items():
        mol = Chem.MolFromSmiles(smiles)
        products = c3.apply_op(mol, name)
        assert products, name
        for product in products:
            change = c3.formula_counts(Chem.MolFromSmiles(product))
            change.subtract(c3.formula_counts(mol))
            assert c3.clean_counter(change) == c3.clean_counter(c3.DELTAS[name]), name


def test_sequence_table_holds_one_and_two_step_deltas():
    table = dict(c3.SEQUENCES)
    assert len(c3.SEQUENCES) == 19 + 19 * 19
    assert table[("hydroxylation",)] == pytest.approx(15.9949146, abs=1e-6)
    assert table[("demethylation", "O-methylation")] == pytest.approx(0.0, abs=1e-9)
    assert ("hexosylation",) in c3.matching_sequences(162.052824, 1e-3)


def test_products_follow_the_seed_mass_difference_and_the_inferred_formulas():
    seeds = [("Oc1ccccc1", 0.9)]
    found = c3.enumerate_products(seeds, ANISOLE_MASS, ["C7H8O"])
    assert found["COc1ccccc1"]["steps"] == 1 and found["COc1ccccc1"]["cosine"] == 0.9
    assert not c3.enumerate_products(seeds, 400.0, ["C7H8O"])
    assert not c3.enumerate_products(seeds, ANISOLE_MASS, ["C20H40O"])


def test_top_formulas_are_the_three_closest_in_mass():
    mass = c3.formula_mass("C10H12O2")
    frequent = [["C10H12O2", 5], ["C9H8O3", 400], ["C11H16O", 3], ["C10H10NO2", 2], ["C5H5N5", 1]]
    assert c3.top_formulas(mass, frequent)[0] == "C10H12O2" and len(c3.top_formulas(mass, frequent)) == 3


def test_cap_keeps_the_best_seed_cosines():
    products = {f"p{i}": {"steps": 1 + i % 2, "cosine": i / 300, "seed": 0} for i in range(300)}
    kept = c3.cap_products(products)
    assert len(kept) == 200 and "p299" in kept and "p0" not in kept and "p99" not in kept and "p100" in kept


def test_merge_r3_margin_tier_limit_and_skips():
    pool = [f"s{i}" for i in range(1, 26)]
    keys = [f"k{i}" for i in range(1, 26)]
    ice = {s: 0.0 for s in pool}
    gl = dict(ice)
    products = {f"n{i}": {"key": f"kn{i}", "cosine": 1 - i / 100} for i in range(8)}
    for i in range(8):
        ice[f"n{i}"] = gl[f"n{i}"] = 2.0 + i
    merged, inserted = c3.merge_r3(pool, keys, products, ice, gl, tier=False)
    assert len(merged) == 25 and len(inserted) == 5 and merged[0] == "n7"
    merged, inserted = c3.merge_r3(pool, keys, products, ice, gl, tier=True)
    assert merged[:2] == pool[:2] and merged[2] == "n7"
    inside = dict(products, dup={"key": "k3", "cosine": 0.5})
    ice["dup"] = gl["dup"] = 99.0
    assert "dup" not in c3.merge_r3(pool, keys, inside, ice, gl, tier=False)[0]
    ice_small = {s: 0.0 for s in pool}
    assert c3.merge_r3(pool, keys, products, ice_small, dict(ice_small), tier=False)[0] == pool


def test_merge_r1_puts_the_five_best_products_in_ranks_21_to_25_and_matches_t064():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("t064_merge", Path("scripts/t064_merge.py"))
    t064 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t064)
    pool = [f"s{i}" for i in range(1, 26)]
    keys = [f"k{i}" for i in range(1, 26)]
    ice = {s: float(i % 3) for i, s in enumerate(pool)}
    gl = dict(ice)
    products = {f"n{i}": {"key": f"kn{i}", "cosine": 1 - i / 100} for i in range(8)}
    for i in range(7):
        ice[f"n{i}"] = gl[f"n{i}"] = 2.0 + i      # n7 stays unscored
    merged, inserted = c3.merge_r1(pool, keys, products, ice, gl)
    assert merged[:20] == pool[:20] and merged[20:] == ["n6", "n5", "n4", "n3", "n2"] and inserted == merged[20:] and len(merged) == 25
    key_of = dict(zip(pool, keys), **{s: i["key"] for s, i in products.items()})
    expected = t064.rule_lists(keys, dict(zip(keys, pool)), False, products, ice, gl)["R1"]
    assert [key_of[s] for s in merged] == expected
    short = c3.merge_r1(pool[:12], keys[:12], products, ice, gl)[0]
    assert short[:12] == pool[:12] and len(short) == 17
    assert c3.merge_r1(pool, keys, {}, ice, gl) == (pool, [])
    assert c3.merge_r1(pool, keys, {"dup": {"key": "k3", "cosine": 0.5}}, dict(ice, dup=99.0), dict(gl, dup=99.0))[0] == pool


def test_insert_needs_the_margin_and_unscored_items_do_not_move():
    pool = ["a", "b", "c", "d"]
    assert c3.insert_products(pool, [1.0, 0.0, None, 0.0], [("x", 0.4)], tier=False) == pool
    assert c3.insert_products(pool, [1.0, 0.0, None, 0.0], [("x", 0.6)], tier=False) == ["a", "x", "b", "c", "d"]
    assert c3.insert_products(pool, [1.0, 1.0, 1.0, 0.0], [("x", None)], tier=False) == pool


def write_index(folder, rows):
    rows = sorted(rows, key=lambda r: r[1])
    smiles = [r[0].encode() for r in rows]
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in smiles])]).astype(np.int64)
    np.save(folder / "mass.npy", np.array([r[1] for r in rows], dtype=np.float64))
    np.save(folder / "off.npy", offsets)
    np.save(folder / "smiles.npy", np.frombuffer(b"".join(smiles), dtype=np.uint8))
    np.save(folder / "ik14.npy", np.array([c3.raw_key(r[0]).encode() for r in rows], dtype="S14"))
    for name in ("cid", "lsid", "lpmid", "lcid"):
        np.save(folder / f"{name}.npy", np.zeros(len(rows), dtype=np.float32))


def test_pubchem_filter_uses_raw_keys_and_tautomer_matching_keys(tmp_path):
    ketone, enol, other = "O=C1CCCC1", "OC1=CCCC1", "OC1CCCC1C"
    write_index(tmp_path, [(ketone, c3.formula_mass("C5H8O")), ("CCCCO", c3.formula_mass("C4H10O"))])
    index = c3.Index(tmp_path)
    assert c3.found_mask(index, [c3.raw_key(ketone), c3.raw_key(other)]).tolist() == [True, False]
    assert c3.raw_key(ketone) != c3.raw_key(enol)
    known = c3.known_in_pubchem(tmp_path, [ketone, enol, other])
    assert known == {ketone, enol}
    kept = c3.filter_products(tmp_path, {"m": {enol: {"steps": 1, "cosine": 1}, other: {"steps": 2, "cosine": 1}}})
    assert list(kept["m"]) == [other] and kept["m"][other]["key"] == c3.match_key(other)


def test_window_formulas_counts_the_index_window(tmp_path):
    write_index(tmp_path, [("CCCCO", c3.formula_mass("C4H10O")), ("CC(C)CO", c3.formula_mass("C4H10O")), ("CCCC", c3.formula_mass("C4H10"))])
    index = c3.Index(tmp_path)
    assert c3.window_formulas(index, c3.formula_mass("C4H10O")) == [["C4H10O", 2]]


def test_analog_seeds_rank_the_library_by_modified_cosine(tmp_path):
    spectra = {
        "AAAAAAAAAAAAAA": ("CCO", 100.0, [50.0, 60.0, 70.0, 90.0], [1.0, 0.8, 0.5, 0.3]),
        "BBBBBBBBBBBBBB": ("CCCO", 114.0, [30.0, 44.0, 74.0, 100.0], [0.9, 1.0, 0.4, 0.2]),
        "CCCCCCCCCCCCCC": ("CCCCO", 128.0, [25.0, 81.0, 101.0, 120.0], [1.0, 0.6, 0.5, 0.4]),
    }
    ik, smi, mz, it = zip(*[(k, v[0], v[2], v[3]) for k, v in spectra.items()])
    train = pl.DataFrame({
        "inchikey14": list(ik), "ms2_mzs": list(mz), "ms2_normalized_intensities": list(it),
        "precursor_mz": [v[1] + 1.007276 for v in spectra.values()], "adduct": ["[M+H]+"] * 3, "ionization_mode": ["positive"] * 3})
    train.write_parquet(tmp_path / "train.parquet")
    structures = pl.DataFrame({"inchikey14": list(ik), "smiles": list(smi)})
    query = pd.DataFrame({
        "molecule_id": ["q", "q"], "ms2_mzs": [list(mz[0]), list(mz[0])], "ms2_normalized_intensities": [list(it[0]), list(it[0])],
        "precursor_mz": [114.0 + 1.007276] * 2, "adduct": ["[M+H]+"] * 2, "ionization_mode": ["positive"] * 2})
    seeds = c3.AnalogSeeds(tmp_path / "train.parquet", query, structures, tmp_path / "store")
    assert seeds.mass("q") == pytest.approx(114.0, abs=1e-6)
    found = seeds.seeds("q")
    assert found[0][0] == "CCO" and found[0][1] > 0.9


# ------------------------------------------------------------------------------------------ T-070: guards and budgets

def test_priority_order_puts_weak_library_matches_first():
    lib = {"a": 0.95, "b": 0.2, "c": 0.5, "d": 0.9, "e": float("nan"), "f": 0.2}
    order, priority = c3.priority_order(["a", "b", "c", "d", "e", "f", "g"], lib)
    assert order == ["b", "f", "c", "d", "a", "e", "g"] and priority == ["b", "f", "c"]
    order, priority = c3.priority_order(["x", "y"], {"x": 1.0, "y": 0.99})
    assert order == ["y", "x"] and priority == ["x", "y"]


def spectrum_row(**overrides):
    row = {"molecule_id": "m_1", "spectrum_id": "s_1", "ms2_mzs": [50.0, 80.0], "ms2_normalized_intensities": [0.5, 1.0], "precursor_mz": 301.0,
           "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF"}
    return {**row, **overrides}


def test_sanitize_keeps_good_rows_and_drops_unusable_ones():
    frame = pd.DataFrame([
        spectrum_row(),
        spectrum_row(spectrum_id="s_2", ms2_mzs=None),
        spectrum_row(spectrum_id="s_3", ms2_mzs=[1.0, float("nan")], ms2_normalized_intensities=[0.0, 1.0]),
        spectrum_row(spectrum_id="s_4", precursor_mz=float("nan")),
        spectrum_row(spectrum_id="s_5", precursor_mz=1.0e6),
        spectrum_row(spectrum_id="s_6", ms2_mzs=[50.0, 80.0, 90.0]),
        spectrum_row(spectrum_id="s_7", adduct=None, ionization_mode=None),
        spectrum_row(spectrum_id="s_8", adduct="[M-H]-", ionization_mode=None),
        spectrum_row(molecule_id=None),
        spectrum_row(molecule_id="m_9"),
    ])
    out, report = c3.sanitize_test_frame(frame, ids={"m_1"})
    assert list(out.spectrum_id) == ["s_1", "s_6", "s_8"]
    assert report["dropped"] == {"no_usable_peaks": 2, "precursor_out_of_range": 2, "no_ionization_mode": 1, "no_molecule_or_not_requested": 2}
    assert list(out.ionization_mode) == ["positive", "positive", "negative"]
    assert len(out.ms2_mzs[1]) == 2 and out.ms2_mzs[0].dtype == np.float64


def test_sanitize_allows_unknown_adducts_and_missing_optional_columns():
    frame = pd.DataFrame([spectrum_row(adduct="[M+Zn]2+", ionization_mode="positive")]).drop(columns=["instrument_type"])
    out, report = c3.sanitize_test_frame(frame)
    assert len(out) == 1 and report["unknown_adduct_rows"] == 1
    bare = pd.DataFrame([spectrum_row()]).drop(columns=["adduct", "ionization_mode"])
    with pytest.raises(KeyError):
        c3.sanitize_test_frame(bare.drop(columns=["precursor_mz"]))
    out, report = c3.sanitize_test_frame(bare)
    assert len(out) == 0 and report["dropped"] == {"no_ionization_mode": 1}


def test_sanitize_caps_the_spectra_per_molecule_on_the_most_peaks():
    rows = [spectrum_row(spectrum_id=f"s_{i}", ms2_mzs=list(range(1, 3 + i % 5)), ms2_normalized_intensities=[1.0] * (2 + i % 5)) for i in range(10)]
    out, report = c3.sanitize_test_frame(pd.DataFrame(rows), max_spectra=4)
    assert len(out) == 4 and report["molecules_capped"] == 1
    assert min(len(v) for v in out.ms2_mzs) >= 5


def test_deadline_helpers_raise_when_the_time_has_passed():
    c3.check_deadline(None)
    c3.check_deadline(time.time() + 60)
    with pytest.raises(TimeoutError):
        c3.check_deadline(time.time() - 1)
    with pytest.raises(TimeoutError):
        c3.enumerate_products([("CCO", 1.0)], 62.0, ["C2H6O"], deadline=time.time() - 1)
    assert c3.enumerate_job(("m", [("CCO", 1.0)], 62.0, ["C2H6O"], 1e-9))[1] is None
    assert c3.enumerate_job(("m", [("CCO", 1.0)], 62.0, ["C2H6O"]))[0] == "m"


def test_filter_and_window_stop_at_a_passed_deadline(tmp_path):
    write_index(tmp_path, [("CCCCO", c3.formula_mass("C4H10O")), ("CCCC", c3.formula_mass("C4H10"))])
    past = time.time() - 1
    with pytest.raises(TimeoutError):
        c3.filter_products(tmp_path, {"m": {"CCO": {"steps": 1, "cosine": 1}}}, deadline=past)
    with pytest.raises(TimeoutError):
        c3.window_formulas(c3.Index(tmp_path), c3.formula_mass("C4H10O"), deadline=past)


def test_pool_collect_returns_what_finished_before_the_deadline():
    with mp.get_context("spawn").Pool(2) as pool:
        results, finished = c3.pool_collect(pool, abs, [-1, -2, -3], time.time() + 30)
    assert sorted(results) == [1, 2, 3] and finished


def test_molecules_without_a_usable_spectrum_are_reported_not_searched(tmp_path):
    train = pl.DataFrame({"inchikey14": ["AAAAAAAAAAAAAA"], "ms2_mzs": [[50.0, 60.0]], "ms2_normalized_intensities": [[1.0, 0.5]],
                          "precursor_mz": [101.0], "adduct": ["[M+H]+"], "ionization_mode": ["positive"]})
    train.write_parquet(tmp_path / "train.parquet")
    structures = pl.DataFrame({"inchikey14": ["AAAAAAAAAAAAAA"], "smiles": ["CCO"]})
    query = pd.DataFrame({"molecule_id": ["q", "q"], "ms2_mzs": [[900.0], [900.0]], "ms2_normalized_intensities": [[1.0], [1.0]],
                          "precursor_mz": [101.0, 101.0], "adduct": ["[M+H]+"] * 2, "ionization_mode": ["positive"] * 2})
    seeds = c3.AnalogSeeds(tmp_path / "train.parquet", query, structures, tmp_path / "store")
    assert not seeds.has_spectra("q") and not seeds.has_spectra("unknown")
    with pytest.raises(c3.NoSpectra):
        seeds.seeds("q")
    with pytest.raises(c3.NoSpectra):
        seeds.mass("q")


def test_pool_map_keeps_the_order_with_chunks_and_stops_at_a_passed_deadline():
    with mp.get_context("spawn").Pool(2) as pool:
        assert c3.pool_map(pool, abs, [-3, -1, -2, -5, -4], 2, time.time() + 30) == [3, 1, 2, 5, 4]
        assert c3.pool_map(pool, abs, [-1, -2], 1) == [1, 2]


def test_match_keys_uses_the_pool_above_200_structures():
    smiles = [f"C{'C' * i}O" for i in range(1, 260)]
    keys = c3.match_keys(smiles, workers=2, deadline=time.time() + 120)
    assert len(keys) == 259 and all(keys.values())
    assert keys == c3.match_keys(smiles)
