import numpy as np
import polars as pl

from src.tier_ranker import TIER_THRESHOLD, tier_ranker_order


class FakeBooster:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def feature_name(self):
        return ["lib_entropy"]

    def predict(self, matrix):
        assert matrix.shape == (len(self.scores), 1)
        return self.scores


def frame(lib_entropy, mass_error):
    return pl.DataFrame({"lib_entropy": lib_entropy, "mass_error": mass_error})


def test_tier_comes_first_by_similarity_then_the_ranker():
    data = frame([0.2, 0.9, -1.0, 0.75, 0.5], [0.0, 0.0, 0.0, 0.0, 0.0])
    order = tier_ranker_order(data, FakeBooster([0.1, 0.0, 0.9, 0.0, 0.5]))
    assert order.tolist() == [1, 3, 2, 4, 0]


def test_tier_threshold_is_included():
    data = frame([TIER_THRESHOLD, 0.69], [0.0, 0.0])
    assert tier_ranker_order(data, FakeBooster([0.0, 1.0])).tolist() == [0, 1]


def test_ties_go_to_the_smaller_mass_error_then_the_frame_order():
    data = frame([0.8, 0.8, 0.8, 0.1, 0.1, 0.1], [0.003, -0.001, 0.001, 0.0, 0.0, 0.0])
    order = tier_ranker_order(data, FakeBooster([0, 0, 0, 0.5, 0.5, 0.5]))
    assert order.tolist() == [1, 2, 0, 3, 4, 5]


def test_no_tier_orders_everything_by_the_ranker():
    data = frame([0.1, -1.0, 0.3], [0.0, 0.0, 0.0])
    assert tier_ranker_order(data, FakeBooster([0.2, 0.9, 0.5])).tolist() == [1, 2, 0]
