import time
import types

import pytest

from src import r3_background as bg


class FakeSeeds:
    def __init__(self, found, bad=()):
        self.found, self.bad = found, set(bad)

    def mass(self, mid):
        if mid in self.bad:
            raise FakeC3.NoSpectra(mid)
        return 300.0

    def seeds(self, mid):
        if mid == "slow":
            time.sleep(0.05)
        if mid == "boom":
            raise RuntimeError("search failed")
        return self.found.get(mid, [])


class FakeC3:
    class NoSpectra(Exception):
        pass

    @staticmethod
    def top_formulas(mass, frequent):
        return ["C10H12O"]

    @staticmethod
    def window_formulas(index, mass, deadline):
        return [["C10H12O", 3]]

    @staticmethod
    def cap_products(products, limit=200):
        return dict(list(products.items())[:limit])


def make(tmp_path, ids, **overrides):
    config = dict(out_dir=str(tmp_path), ids=ids, t_start=time.time(), limit_s=3600, workers=3, index_dir="unused")
    config.update(overrides)
    return bg.Background(config)


def test_order_is_lowest_cosine_first_and_ties_keep_input_order():
    position = {"a": 0, "b": 1, "c": 2, "d": 3}
    assert bg.order_by_cosine({"a": 0.9, "b": 0.2, "c": 0.9, "d": 0.2}, position) == ["b", "d", "a", "c"]


def test_json_files_are_replaced_whole(tmp_path):
    bg.write_json(tmp_path / "x.json", {"a": 1})
    bg.write_json(tmp_path / "x.json", {"a": 2})
    assert bg.read_json(tmp_path / "x.json") == {"a": 2}
    assert bg.read_json(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{")
    assert bg.read_json(tmp_path / "bad.json") is None
    assert not list(tmp_path.glob("*.tmp"))


def test_results_pick_up_batches_as_they_appear(tmp_path):
    results = bg.Results(tmp_path)
    assert results.plan() is None and results.refresh() == {} and results.done() is None
    bg.write_json(tmp_path / "plan.json", {"order": ["a", "b"], "outcomes": {}})
    bg.write_json(tmp_path / "batch_000.json", {"molecules": {"a": bg.outcome("products", "", products={"CCO": {"cosine": 0.5}})}})
    assert results.plan()["order"] == ["a", "b"]
    assert set(results.refresh()) == {"a"}
    bg.write_json(tmp_path / "batch_001.json", {"molecules": {"b": bg.outcome("unchanged", "no products")}})
    assert set(results.refresh()) == {"a", "b"}
    assert results.outcomes["a"]["products"]["CCO"]["cosine"] == 0.5


def test_seed_stage_gives_data_to_good_molecules_and_an_outcome_to_the_others(tmp_path):
    run = make(tmp_path, ["a", "none", "boom", "gone", "slow"])
    seeds = FakeSeeds({"a": [("CCO", 0.8), ("CCC", 0.6)], "slow": [("CC", 0.4)]}, bad=["gone"])
    ready, early = run.seed_stage(FakeC3, seeds, index=None)
    assert set(ready) == {"a", "none", "slow"}
    assert ready["a"]["cosine"] == 0.8 and ready["none"]["cosine"] == 0.0 and ready["a"]["formulas"] == ["C10H12O"]
    assert early["boom"]["status"] == "failed" and "search failed" in early["boom"]["reason"]
    assert early["gone"]["status"] == "skipped"


def test_seed_budget_overrun_is_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "SEED_S", 0.01)
    ready, early = make(tmp_path, ["slow"]).seed_stage(FakeC3, FakeSeeds({"slow": [("CC", 0.4)]}), index=None)
    assert not ready and early["slow"]["status"] == "failed"


def test_time_limit_leaves_molecules_without_outcome(tmp_path):
    run = make(tmp_path, ["a", "b"], limit_s=-1)
    ready, early = run.seed_stage(FakeC3, FakeSeeds({}), index=None)
    assert ready == {} and early == {}
    results = {}
    run.fail_rest(["a"], results, "budget")
    assert results == {}
    make(tmp_path, ["a"]).fail_rest(["a"], results, "budget")
    assert results["a"] == {"status": "failed", "reason": "budget"}


def test_fail_rest_keeps_existing_outcomes(tmp_path):
    results = {"a": bg.outcome("unchanged", "x")}
    make(tmp_path, ["a", "b"]).fail_rest(["a", "b"], results, "budget")
    assert results["a"]["status"] == "unchanged" and results["b"]["status"] == "failed"


def test_filter_stage_splits_products_from_empty_molecules(tmp_path):
    c3 = types.SimpleNamespace(cap_products=FakeC3.cap_products,
                               filter_products=lambda folder, pending, workers, deadline: {"a": {"CCO": {"cosine": 1}}, "b": {}})
    results = {}
    found = {"a": {"CCO": {}, "CCC": {}}, "b": {"CO": {}}, "c": {}}
    capped = make(tmp_path, ["a", "b", "c"]).filter_stage(c3, found, results)
    assert capped == {"a": {"CCO": {"cosine": 1}}}
    assert results["b"]["reason"].startswith("no product left") and results["c"]["reason"] == "no products"


def test_filter_failure_fails_the_batch_only(tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("index unreadable")

    c3 = types.SimpleNamespace(cap_products=FakeC3.cap_products, filter_products=boom)
    results = {}
    assert make(tmp_path, ["a"]).filter_stage(c3, {"a": {"CCO": {}}}, results) == {}
    assert results["a"]["status"] == "failed" and "index unreadable" in results["a"]["reason"]


def test_enumeration_without_jobs_starts_no_pool(tmp_path):
    assert make(tmp_path, []).enumeration_stage(FakeC3, [], {}) == {}


def test_launch_helpers(tmp_path):
    env = bg.background_env(3, "/tmp/numba")
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["NUMBA_NUM_THREADS"] == "3" and env["NUMBA_CACHE_DIR"] == "/tmp/numba"
    assert bg.background_env(0, "x")["OMP_NUM_THREADS"] == "1"
    assert "src.r3_background" in bg.ENTRY_SCRIPT.format(stash="/stash") and "'/stash'" in bg.ENTRY_SCRIPT.format(stash="/stash")


def test_cores_and_priority_never_raise():
    cores = bg.usable_cores()
    assert cores and all(isinstance(core, int) for core in cores)
    assert isinstance(bg.memory_report(), dict)


def test_library_build_waits_for_free_memory_but_not_for_ever(tmp_path, monkeypatch):
    run = make(tmp_path, ["a"], min_free_mb=5000)
    monkeypatch.setattr(bg, "MEMORY_STEP_S", 0.01)
    monkeypatch.setattr(bg, "available_memory_mb", lambda: None)
    run.wait_for_memory()
    assert run.stats["memory_wait_s"] < 1 and run.stats["memory_free_mb"] is None
    values = iter([100, 100, 9000])
    monkeypatch.setattr(bg, "available_memory_mb", lambda: next(values))
    run.wait_for_memory()
    assert run.stats["memory_free_mb"] == 9000
    monkeypatch.setattr(bg, "available_memory_mb", lambda: 100)
    monkeypatch.setattr(bg, "MEMORY_WAIT_S", 0.05)
    run.wait_for_memory()
    assert run.stats["memory_free_mb"] == 100 and run.stats["memory_wait_s"] >= 0.05


def test_finish_writes_the_end_marker(tmp_path):
    run = make(tmp_path, ["a"])
    run.finish("RuntimeError('x')")
    done = bg.read_json(tmp_path / "done.json")
    assert done["crash"] == "RuntimeError('x')" and bg.read_json(tmp_path / "stats.json")["crash"] == "RuntimeError('x')"


def test_budgets_are_stretched_by_the_config_scale(tmp_path):
    assert make(tmp_path, []).budget(60) == 60
    assert make(tmp_path, [], budget_scale=6).budget(60) == 360


def test_a_stretched_seed_budget_lets_a_slow_molecule_through(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "SEED_S", 0.01)
    seeds = FakeSeeds({"slow": [("CC", 0.4)]})
    assert make(tmp_path, ["slow"]).seed_stage(FakeC3, seeds, index=None)[1]["slow"]["status"] == "failed"
    ready, early = make(tmp_path, ["slow"], budget_scale=100).seed_stage(FakeC3, seeds, index=None)
    assert "slow" in ready and not early


def test_the_background_run_uses_the_cores_it_was_given_without_giving_up_another(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "current_cores", lambda: [1, 2, 3])
    run = make(tmp_path, [])
    assert run.cores == [1, 2, 3] and run.workers == 3
    monkeypatch.setattr(bg, "current_cores", lambda: [0, 1, 2, 3])
    assert bg.usable_cores() == [1, 2, 3]
