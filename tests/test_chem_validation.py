import numpy as np
import polars as pl

from src.chem import neutral_mass, ppm_error
from src.validation import build_queries, library_mask, training_mask, weighted_score

CAFFEINE_MASS = 194.080376


def test_neutral_mass_from_common_adducts():
    assert abs(ppm_error(neutral_mass(195.087652, "[M+H]+"), CAFFEINE_MASS)) < 1
    assert abs(ppm_error(neutral_mass(193.073100, "[M-H]-"), CAFFEINE_MASS)) < 1
    assert abs(ppm_error(neutral_mass(389.168028, "[2M+H]+"), CAFFEINE_MASS)) < 1


def test_unknown_adduct_gives_none():
    assert neutral_mass(200.0, "[M+Xe]+") is None


def _toy_meta() -> pl.DataFrame:
    rows = [("enveda-np-examples", "NP1"), ("gnps", "NP1"), ("enveda-np-examples", "NP2")]
    rows += [("enveda-180", f"S{i}") for i in range(3000) for _ in range(2)]
    return pl.DataFrame(rows, schema=["ingest_lib", "inchikey14"], orient="row")


def test_splits_are_disjoint_and_reproducible():
    meta = _toy_meta()
    q1, q2 = build_queries(meta), build_queries(meta)
    assert q1.equals(q2)
    np_keys = set(q1.filter(pl.col("split") == "np")["molecule_id"])
    control_keys = set(q1.filter(pl.col("split") == "control")["molecule_id"])
    assert np_keys == {"NP1", "NP2"}
    assert len(control_keys) == 2000 and not np_keys & control_keys


def test_masks_hide_the_right_rows():
    meta = _toy_meta()
    queries = build_queries(meta)
    class1 = library_mask(meta, queries, "np", "class1")
    class2 = library_mask(meta, queries, "np", "class2")
    assert class1.tolist()[:3] == [False, True, False]  # NP1 keeps its gnps spectrum
    assert class2.tolist()[:3] == [False, False, False]
    assert class2[3:].all()
    assert training_mask(meta, queries).sum() == len(meta) - 3 - 2 * 2000


def test_masks_on_matching_key_hide_tautomers_too():
    meta = _toy_meta()
    queries = build_queries(meta)
    meta = pl.concat([meta, pl.DataFrame({"ingest_lib": ["gnps", "gnps"], "inchikey14": ["NP1_TAUTOMER", "OTHER"]})])
    match_key_of = {"NP1": "K1", "NP1_TAUTOMER": "K1", "NP2": "K2", "OTHER": "K3"}
    raw = library_mask(meta, queries, "np", "class2")
    by_key = library_mask(meta, queries, "np", "class2", match_key_of)
    assert raw[-2:].tolist() == [True, True]
    assert by_key[-2:].tolist() == [False, True]
    assert library_mask(meta, queries, "np", "class1", match_key_of).tolist() == library_mask(meta, queries, "np", "class1").tolist()
    assert not training_mask(meta, queries, match_key_of)[-2]
    assert training_mask(meta, queries, match_key_of)[-1]


def test_weighted_score():
    assert np.isclose(weighted_score({"class1": 1.0, "class2": 0.5}), 0.1 + 0.225)
