import numpy as np
import polars as pl
import pytest

from src import cvjoint_rank as cr


def test_expected_rr_ties_and_cutoff():
    assert cr.expected_rr(np.array([3.0, 2.0, 1.0]), np.array([False, True, False])) == pytest.approx(0.5)
    assert cr.expected_rr(np.array([1.0, 1.0]), np.array([True, False])) == pytest.approx((1 + 0.5) / 2)
    assert cr.expected_rr(np.array([1.0, 2.0]), np.array([False, False])) == 0.0
    score = np.concatenate([np.arange(30, 0, -1.0), [0.0]])
    truth = np.zeros(31, bool)
    truth[-1] = True
    assert cr.expected_rr(score, truth) == 0.0


def test_group_sizes_requires_contiguous_queries():
    df = pl.DataFrame(dict(query=["a", "a", "b", "c", "c", "c"]))
    assert list(cr.group_sizes(df)) == [2, 1, 3]
    with pytest.raises(AssertionError):
        cr.group_sizes(pl.DataFrame(dict(query=["a", "b", "a"])))


def test_with_truth_keeps_order_and_drops_lists_without_truth():
    df = pl.DataFrame(dict(query=["b", "b", "a", "a", "c"], is_truth=[False, True, False, False, True]))
    out = cr.with_truth(df)
    assert out["query"].to_list() == ["b", "b", "c"]


def toy_lists(n_queries: int, n_cand: int = 20, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_queries):
        truth = rng.integers(n_cand)
        for c in range(n_cand):
            signal = rng.normal() + (2.0 if c == truth else 0.0)
            rows.append(dict(query=f"q{q:04d}", fold=q % 5, is_truth=bool(c == truth), x=signal, noise=rng.normal()))
    return pl.DataFrame(rows)


def test_oof_ranker_learns_signal_deterministically(monkeypatch):
    monkeypatch.setattr(cr, "MAX_ROUNDS", 60)
    monkeypatch.setattr(cr, "EARLY_STOP", 20)
    df = toy_lists(300)
    s, rounds = cr.oof_scores(df, ["x", "noise"])
    assert set(rounds) == {0, 1, 2, 3, 4}
    rr = cr.list_rr(df.with_columns(pl.Series("s", s)), "s")["rr"].mean()
    rr_noise = cr.list_rr(df, "noise")["rr"].mean()
    assert rr > rr_noise + 0.2
    s2, _ = cr.oof_scores(df, ["x", "noise"])
    assert np.array_equal(s, s2)


def test_oof_fold_isolation(monkeypatch):
    seen = []

    class Model:
        best_iteration = 1

        def predict(self, x, num_iteration=None):
            return np.zeros(len(x))

    def fake_fit(train, features):
        seen.append(set(train["fold"].unique().to_list()))
        return Model()

    monkeypatch.setattr(cr, "fit", fake_fit)
    df = toy_lists(25)
    cr.oof_scores(df, ["x"])
    assert seen == [{1, 2, 3, 4}, {0, 2, 3, 4}, {0, 1, 3, 4}, {0, 1, 2, 4}, {0, 1, 2, 3}]


def test_strata_and_criteria():
    df = pl.DataFrame(dict(query=["a"] * 3 + ["b"] * 2, fold=[0, 0, 0, 1, 1], is_truth=[True, False, False, False, False],
                           isnp=[1.0, 0, 0, 0, 0]))
    st = cr.strata(df).sort("query")
    assert st["truth"].to_list() == ["NP", "absent"] and st["size"].to_list() == ["2-49", "2-49"]
    ok = cr.criteria(dict(chan=0.5, full=0.52, spec=0.5, prior=0.4))
    assert all(ok.values())
    assert not cr.criteria(dict(chan=0.5, full=0.519, spec=0.5, prior=0.4))["full_ge_chan_plus_margin"]
    assert not cr.criteria(dict(chan=0.5, full=0.6, spec=0.6, prior=0.5))["prior_lt_chan"]


def test_shuffle_within_keeps_lists_and_moves_truth():
    df = toy_lists(50).sort(["query", "is_truth"], descending=[False, True])
    out = cr.shuffle_within(df)
    assert out.height == df.height and len(cr.group_sizes(out)) == 50
    assert out.sort(["query", "x"]).equals(df.sort(["query", "x"]))
    first = out.group_by("query", maintain_order=True).first()["is_truth"]
    assert first.mean() < 0.5
    assert out.equals(cr.shuffle_within(df))
