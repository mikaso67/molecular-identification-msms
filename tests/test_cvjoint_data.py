import numpy as np
import polars as pl

from src import cvjoint_data as cj


def fake_tier(rows):
    """rows: (mass, smiles, key, lsid, lpmid, np_bits), sorted by mass."""
    sm = [r[1].encode() for r in rows]
    off = np.concatenate([[0], np.cumsum([len(s) for s in sm])]).astype(np.int64)
    return cj.Tier(np.array([r[0] for r in rows]), off, np.frombuffer(b"".join(sm), np.uint8),
                   np.array([r[2].encode() for r in rows], "S14"), np.array([r[3] for r in rows], np.float16),
                   np.array([r[4] for r in rows], np.float16), np.array([r[5] for r in rows], np.uint8))


ETHANOL, DME = "CCO", "COC"
M = 46.041865


def test_isomers_forces_truth_and_checks_formula():
    tier = fake_tier([(M - 1e-5, DME, "KEYDME", 1.0, 0.5, 0), (M, ETHANOL, "KEYETH", 2.0, 1.0, 3),
                      (M + 1e-5, "CC=O", "KEYBAD", 0.0, 0.0, 0), (M + 1e-5, DME, "KEYDME", 0.0, 0.0, 0)])
    out, info = cj.isomers(tier, {}, "C2H6O", M, {"KEYETH"}, np.random.default_rng(0), cap=5)
    keys = [c["key14"] for c in out]
    assert keys[0] == "KEYETH" and out[0]["is_truth"]
    assert sorted(keys) == ["KEYDME", "KEYETH"]
    assert info["truth_in_tier"] and info["truth_in_list"] and info["window_keys"] == 3
    assert out[0]["pop"] == 3.0 and out[0]["np_bits"] == 3 and out[0]["kind"] == 1


def test_isomers_cap_and_truth_absent():
    rows = [(M, DME, f"K{i:013d}", 0.0, 0.0, 0) for i in range(10)]
    out, info = cj.isomers(fake_tier(rows), {}, "C2H6O", M, {"TRUTH"}, np.random.default_rng(0), cap=4)
    assert len(out) == 4 and not any(c["is_truth"] for c in out)
    assert not info["truth_in_tier"] and not info["truth_in_list"]


def test_isomers_table_rows_and_truth_from_table():
    tier = fake_tier([(M, DME, "KEYDME", 1.0, 0.0, 0)])
    table = cj.table_by_formula(pl.DataFrame(dict(smiles=[ETHANOL, DME], key14=["KEYETH", "KEYDME"], formula=["C2H6O"] * 2)))
    out, info = cj.isomers(tier, table, "C2H6O", M, {"KEYETH"}, np.random.default_rng(0))
    by_key = {c["key14"]: c for c in out}
    assert by_key["KEYDME"]["kind"] == 1 and by_key["KEYETH"]["kind"] == -1
    assert by_key["KEYETH"]["is_truth"] and by_key["KEYETH"]["pop"] == 0.0
    assert info["truth_in_table"] and not info["truth_in_tier"]


def test_joint_features_match_cell_definitions():
    fz = np.array([3.0, 1.0, 2.0])
    pop = np.array([0.0, 12.0, 0.0])
    f = cj.joint_features(fz, pop, np.array([0, 5, 0]), np.array([1, 1, -1]), np.array([False, False, False]))
    fzz = (fz - fz.mean()) / (fz.std() + 1e-9)
    assert np.allclose(f["fzz"], fzz)
    assert np.allclose(f["chan"], fzz + 0.25 * pop)
    assert np.allclose(np.exp(f["lfz_rank"]), [1, 3, 2])
    assert np.allclose(np.exp(f["lchan_rank"]), [2, 1, 3])
    assert f["fz_gap"].max() == 0 and f["chan_gap"].max() == 0
    assert list(f["isnp"]) == [0, 1, 1]
    assert list(f["np_coconut"]) == [0, 1, 0] and list(f["np_npatlas"]) == [0, 1, 0]
    assert np.allclose(f["ln"], np.log(3))
    assert list(f["in_table"]) == [0, 0, 1] and list(f["in_tier"]) == [1, 1, 0]
    assert set(cj.COMPUTABLE) <= set(f)


def test_sample_structures_one_per_formula_no_hidden():
    s = pl.DataFrame(dict(inchikey14=["A", "B", "C", "D", "E"], scorer_key=["A", "B", "C", "X", "E"],
                          formula=["F1", "F1", "F2", "F3", "F4"]))
    out = cj.sample_structures(s, {"X", "E"}, 10)
    assert out["formula"].n_unique() == out.height
    assert not set(out["inchikey14"]) & {"D", "E"}
    assert set(out["formula"]) == {"F1", "F2"}
    assert out.equals(cj.sample_structures(s, {"X", "E"}, 10))
