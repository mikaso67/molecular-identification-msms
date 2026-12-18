import time

import numpy as np
import polars as pl

from src.candidates import CandidatePool, rank_by_mass, top_unique
from src.match_keys import KeyCache

ETHANOL = "CCO"
ETHANOL_KEY = "LFQSCWFLJHTTHZ"


def sleep_forever(smiles):
    time.sleep(60)


def test_unparsable_molecule_is_stored_as_failed(tmp_path):
    cache = KeyCache(tmp_path / "cache.parquet", workers=2)
    keys = cache.get_many(["good", "bad"], [ETHANOL, "C(("])
    cache.close()
    assert keys == [ETHANOL_KEY, "bad"]
    assert cache.entries["bad"] == ("bad", "failed")


def test_exception_in_rdkit_is_stored_as_failed(tmp_path):
    def boom(smiles):
        raise RuntimeError("rdkit")

    cache = KeyCache(tmp_path / "cache.parquet", workers=0, key_fn=boom)
    assert cache.get_many(["x"], ["CCO"]) == ["x"]
    assert cache.entries["x"][1] == "failed"


def test_timeout_is_stored_with_plain_inchikey(tmp_path):
    cache = KeyCache(tmp_path / "cache.parquet", workers=1, timeout=0.5, key_fn=sleep_forever)
    assert cache.get_many(["slow"], [ETHANOL]) == ["slow"]
    cache.close()
    assert cache.entries["slow"] == ("slow", "timeout")


def test_cache_round_trip_does_not_recompute(tmp_path):
    path = tmp_path / "cache.parquet"
    first = KeyCache(path, workers=0)
    assert first.get_many(["e"], [ETHANOL]) == [ETHANOL_KEY]
    first.close()
    assert pl.read_parquet(path).columns == ["inchikey14", "match_key", "status"]

    def must_not_run(smiles):
        raise AssertionError("recomputed")

    second = KeyCache(path, workers=0, key_fn=must_not_run)
    assert second.get_many(["e"], [ETHANOL]) == [ETHANOL_KEY]
    assert second.computed["ok"] == 0


STRUCTURES = pl.DataFrame({
    "inchikey14": ["A", "B", "C", "D", "E"],
    "smiles": ["CCO", "OCC", "CCC", "CCCC", "CCCCC"],
    "exact_mass": [100.0, 100.0001, 100.0002, 100.0003, 100.0004],
})


def test_lazy_top_unique_equals_eager(tmp_path, monkeypatch):
    monkeypatch.setattr("src.candidates.LAZY_BLOCK", 2)
    cache = KeyCache(tmp_path / "cache.parquet", workers=0)
    keys = dict(zip(STRUCTURES["inchikey14"], cache.get_many(STRUCTURES["inchikey14"], STRUCTURES["smiles"])))
    eager = CandidatePool(STRUCTURES, pl.DataFrame({"inchikey14": list(keys), "match_key": list(keys.values())}))
    lazy = CandidatePool(STRUCTURES, key_cache=KeyCache(tmp_path / "other.parquet", workers=0))
    for k in (1, 2, 3, 10):
        assert top_unique(lazy, np.arange(5), k).tolist() == top_unique(eager, np.arange(5), k).tolist()
    assert lazy.smiles[rank_by_mass(lazy, 100.0)].tolist() == eager.smiles[rank_by_mass(eager, 100.0)].tolist()


def test_lazy_top_unique_computes_only_what_it_needs(tmp_path, monkeypatch):
    monkeypatch.setattr("src.candidates.LAZY_BLOCK", 2)
    cache = KeyCache(tmp_path / "cache.parquet", workers=0)
    pool = CandidatePool(STRUCTURES, key_cache=cache)
    assert len(top_unique(pool, np.arange(5), 2)) == 2
    assert len(cache) == 4
