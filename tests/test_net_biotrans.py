import numpy as np
import pytest

pytest.importorskip("rdkit")

from src import net_biotrans as nb
from src import net_extend as ne


def test_transform_masses():
    assert nb.delta_mass(nb.TRANSFORMS["H2O"]) == pytest.approx(18.010565, abs=1e-5)
    assert nb.delta_mass(nb.TRANSFORMS["C6H10O5"]) == pytest.approx(162.052824, abs=1e-5)
    assert nb.delta_mass(nb.TRANSFORMS["SO3"]) == pytest.approx(79.956815, abs=1e-5)


def test_match_transform_sign_and_tolerance():
    assert nb.match_transform(15.9949 + 0.002) == ("O", 1)
    assert nb.match_transform(-162.0528) == ("C6H10O5", -1)
    assert nb.match_transform(15.9949 + 0.005) is None
    assert nb.match_transform(7.0) is None


def test_formula_and_shift():
    phenol, benzene = nb.formula("Oc1ccccc1"), nb.formula("c1ccccc1")
    assert dict(phenol) == {"C": 6, "H": 6, "O": 1}
    assert nb.shift(benzene, "O", 1) == phenol
    assert nb.shift(phenol, "O", -1) == benzene
    assert nb.shift(benzene, "SO3", -1) is None


def test_bonus_weighted_by_rank_and_w():
    lists = {"b": ["c1ccccc1", "CCCCCC"]}
    lst = ["CCCCCCO", "Oc1ccccc1"]
    B = nb.bio_bonus(lst, [("b", 0.8, "O", 1)], lists, {})
    assert B.tolist() == pytest.approx([0.8 / 2, 0.8])


def _spec(peaks, prec):
    mz = np.array(peaks, float)
    w = np.ones(len(mz)) / np.sqrt(len(mz))
    return mz, w, prec


def _toy():
    peaks = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0]
    spectra = {
        "a": {"[M+H]+": _spec(peaks, 200.0 + 15.9949)},
        "b": {"[M+H]+": _spec(peaks, 200.0)},
        "c": {"[M+H]+": _spec(peaks, 230.0)},
    }
    lists = {
        "a": ["CCCCCCCC", "Oc1ccccc1", "CCCCCCC"],
        "b": ["c1ccccc1", "CCCCCC"],
        "c": ["CCCC", "CCCCO"],
    }
    return spectra, lists


def test_edges_match_net_extend():
    spectra, _ = _toy()
    plain, edges_ad = nb.edges_with_adduct(spectra, 0.6)
    _, ref = ne.test_edges(spectra, 0.6)
    assert {m: sorted(v) for m, v in plain.items()} == {m: sorted(v) for m, v in ref.items()}
    t = nb.transform_edges(spectra, edges_ad)
    assert [(b, n, s) for b, _, n, s in t["a"]] == [("b", "O", 1)]
    assert [(b, n, s) for b, _, n, s in t["b"]] == [("a", "O", -1)]
    assert "c" not in t


def test_rerank_without_transform_is_n1c():
    spectra, lists = _toy()
    plain, _ = nb.edges_with_adduct(spectra, 0.6)
    fp = ne.Fingerprints()
    new, spread = nb.rerank_bio(lists, plain, {}, fp, 0.35, 0.2)
    assert spread == 0
    assert new == ne.rerank_all(lists, plain, fp, 0.35)


def test_rerank_bonus_promotes_matching_formula():
    spectra, lists = _toy()
    plain, edges_ad = nb.edges_with_adduct(spectra, 0.6)
    tedges = nb.transform_edges(spectra, edges_ad)
    new, spread = nb.rerank_bio(lists, plain, tedges, ne.Fingerprints(), 0.0, 5.0)
    assert spread >= 1
    assert new["a"][0] == "Oc1ccccc1"
