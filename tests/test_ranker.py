import numpy as np
import polars as pl

from src.candidates import CandidatePool
from src.ranker import (
    FEATURE_GROUPS,
    FEATURES,
    fingerprint_features,
    heavy_atoms,
    mass_features,
    rank_desc,
    rank_frame,
    rule_scores,
    scenario_weights,
    train_ranker,
)


FORMULAS = np.array(["C5H8O2", "C5H8O2", "C5H8O2", "C4H4N2O2"], dtype=object)


def toy_pool() -> CandidatePool:
    """Sorted by mass the keys are A, B, D, C."""
    return CandidatePool(pl.DataFrame({
        "inchikey14": ["A", "B", "C", "D"],
        "smiles": ["C", "C", "C", "C"],
        "exact_mass": [100.0, 100.0005, 100.002, 100.0009],
    }))


def test_heavy_atoms_counts_everything_but_hydrogen():
    assert heavy_atoms("C6H12O6") == 12
    assert heavy_atoms("CH4") == 1
    assert heavy_atoms("C2H5NaO") == 4
    assert heavy_atoms("") == 0


def test_rank_desc_gives_one_to_the_largest():
    assert rank_desc(np.array([0.2, 0.9, 0.5])).tolist() == [3.0, 1.0, 2.0]


def test_mass_features_on_a_toy_window():
    pool = toy_pool()
    window = np.arange(len(pool))
    features = mass_features(pool, FORMULAS, window, 100.0)
    assert features["window_size"].tolist() == [4.0] * 4
    assert features["mass_rank"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert features["same_formula_share"].tolist() == [0.75, 0.75, 0.75, 0.25]
    assert features["closest_formula"].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert abs(features["ppm_error"][1] - 5.0) < 1e-3


def test_fingerprint_features_reward_the_matching_bits():
    probabilities = np.array([0.9, 0.9, 0.1, 0.1], np.float32)
    bits = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], np.float32)
    features = fingerprint_features(bits, probabilities)
    assert features["fp_bernoulli_rank"].tolist() == [1.0, 2.0]
    assert features["fp_tanimoto_gap"][0] == 0.0 and features["fp_tanimoto_gap"][1] < 0
    assert features["fp_bernoulli"][0] > features["fp_bernoulli"][1]


def test_feature_groups_cover_every_feature_once():
    assert len(FEATURES) == len(set(FEATURES)) == sum(len(names) for names in FEATURE_GROUPS.values())


def synthetic_frame(n_molecules: int = 60, size: int = 10, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_molecules):
        label = np.zeros(size, np.int8)
        label[rng.integers(size)] = 1
        signal = label + rng.normal(0, 0.3, size)
        columns = {name: rng.normal(size=size).astype(np.float32) for name in FEATURES}
        columns["analog_score"] = signal.astype(np.float32)
        rows.append(pl.DataFrame({
            "molecule_id": f"M{m}", "scenario": "class2", "label": label, "mass_error": np.zeros(size, np.float32), **columns,
        }))
    return pl.concat(rows)


def test_train_ranker_learns_a_planted_signal():
    frame = synthetic_frame()
    booster = train_ranker(frame, FEATURES, {f"M{m}" for m in range(48, 60)})
    scores = booster.predict(frame.select(FEATURES).to_numpy())
    best = frame.with_columns(pl.Series("score", scores)).filter(pl.col("score") == pl.col("score").max().over("molecule_id"))
    assert best["label"].mean() > 0.8
    assert booster.feature_importance("gain")[FEATURES.index("analog_score")] == booster.feature_importance("gain").max()


def test_rank_frame_orders_by_score_then_mass_error():
    pool = toy_pool()
    frame = pl.DataFrame({
        "molecule_id": ["m"] * 4, "pool_idx": [0, 1, 2, 3], "mass_error": [0.0, 0.0005, 0.002, 0.0009],
    })
    scores = np.array([0.5, 0.5, 0.9, 0.1])
    assert rank_frame(pool, frame, scores)["m"] == ["D", "A", "B", "C"]


def test_rule_scores_put_library_matches_before_the_analog_score():
    frame = pl.DataFrame({"lib_entropy": [-1.0, 0.8, 0.75], "analog_score": [0.9, 0.1, 0.1]})
    order = np.argsort(-rule_scores(frame), kind="stable")
    assert order.tolist() == [1, 2, 0]


def test_scenario_weights_give_class_1_its_share_of_the_total_weight():
    frame = pl.DataFrame({
        "scenario": ["class1"] * 6 + ["class2"] * 20, "molecule_id": [f"a{i // 3}" for i in range(6)] + [f"b{i // 2}" for i in range(20)],
    })
    weights = scenario_weights(frame, 0.18)
    class1, class2 = 2 * weights["class1"], 10 * weights["class2"]
    assert abs(class1 / (class1 + class2) - 0.18) < 1e-9
    assert scenario_weights(frame.filter(pl.col("scenario") == "class2")) == {"class2": 1.0}


def test_no_feature_tells_a_training_structure_from_a_coconut_structure():
    assert not {"in_train", "in_coconut", "lib_visible"} & set(FEATURES)
    assert {"best_library", "best_analog", "window_size"} <= set(FEATURE_GROUPS["molecule"])
