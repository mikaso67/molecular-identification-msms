"""Learned ranker: features of every (molecule, candidate in the 10 ppm window) and a LightGBM lambdarank.

Features come from four channels (mass, library search, analog channel, spectrum-to-fingerprint model)
plus a few properties of the candidate and the molecule. Fingerprint lookups go through `pool_fingerprint_rows`.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import polars as pl

from src.analogs import analog_score_details, strongest_analogs
from src.candidates import CandidatePool, top_unique
from src.evaluation import evaluate_keys
from src.fp_model import bernoulli_log_likelihood, soft_tanimoto
from src.library_search import LibrarySearch
from src.spectra import COSINE, ENTROPY

SEED = 42
EARLY_STOPPING_FRACTION = 0.2
EVAL_AT = [1, 5, 25]
CLASS1_SHARE = 0.10 / 0.55  # share of the training weight given to class 1 (D-016)
FEATURE_GROUPS = {
    "mass": ["ppm_error", "abs_ppm_error", "mass_rank", "same_formula_share", "closest_formula"],
    "library": ["lib_entropy", "lib_cosine"],
    "analog": ["analog_score", "analog_similarity", "analog_tanimoto"],
    "fingerprint": ["fp_bernoulli", "fp_tanimoto", "fp_bernoulli_rank", "fp_tanimoto_rank", "fp_bernoulli_gap", "fp_tanimoto_gap"],
    "candidate": ["heavy_atoms"],
    "molecule": ["n_queries", "positive_share", "window_size", "best_library", "best_analog"],
}
FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")


@lru_cache(maxsize=None)
def heavy_atoms(formula: str) -> int:
    """Number of non-hydrogen atoms of a molecular formula (0 if it cannot be read)."""
    return sum(int(count or 1) for element, count in ELEMENT.findall(formula or "") if element not in ("H", "D"))


@dataclass
class Resources:
    """Everything the features need, loaded once."""

    pool: CandidatePool
    fp_rows: np.ndarray
    pool_fps: np.ndarray
    train_fps: np.ndarray
    structure_of_row: np.ndarray
    library: LibrarySearch
    analog: object
    formulas: np.ndarray
    match_key_of: dict[str, str]


def rank_desc(values: np.ndarray) -> np.ndarray:
    """1 for the largest value (ties in index order)."""
    ranks = np.empty(len(values), np.float32)
    ranks[np.argsort(-values, kind="stable")] = np.arange(1, len(values) + 1)
    return ranks


def mass_features(pool: CandidatePool, formulas: np.ndarray, window: np.ndarray, mass: float) -> dict[str, np.ndarray]:
    ppm = ((pool.masses[window] - mass) / mass * 1e6).astype(np.float32)
    formulas = formulas[window]
    _, inverse, counts = np.unique(formulas, return_inverse=True, return_counts=True)
    closest = formulas[np.argmin(np.abs(ppm))]
    return {
        "ppm_error": ppm,
        "abs_ppm_error": np.abs(ppm),
        "mass_rank": np.argsort(np.argsort(np.abs(ppm), kind="stable"), kind="stable").astype(np.float32) + 1,
        "window_size": np.full(len(window), len(window), np.float32),
        "same_formula_share": (counts[inverse.ravel()] / len(window)).astype(np.float32),
        "closest_formula": (formulas == closest).astype(np.float32),
    }


def fingerprint_features(bits: np.ndarray, probabilities: np.ndarray) -> dict[str, np.ndarray]:
    bernoulli = bernoulli_log_likelihood(probabilities, bits).astype(np.float32)
    tanimoto = soft_tanimoto(probabilities, bits).astype(np.float32)
    return {
        "fp_bernoulli": bernoulli, "fp_tanimoto": tanimoto,
        "fp_bernoulli_rank": rank_desc(bernoulli), "fp_tanimoto_rank": rank_desc(tanimoto),
        "fp_bernoulli_gap": bernoulli - bernoulli.max(), "fp_tanimoto_gap": tanimoto - tanimoto.max(),
    }


def molecule_features(
    resources: Resources, window: np.ndarray, mass: float, query_rows: np.ndarray, allowed: np.ndarray,
    analog_rows: np.ndarray, analog_sims: np.ndarray, probabilities: np.ndarray, positive_share: float,
) -> dict[str, np.ndarray]:
    """Feature columns of the candidates of one molecule."""
    pool, library = resources.pool, resources.library
    bits = np.unpackbits(resources.pool_fps[resources.fp_rows[window]], axis=1).astype(np.float32)
    structures, values = strongest_analogs(analog_rows.ravel(), analog_sims.ravel(), resources.structure_of_row)
    known = structures >= 0
    details = analog_score_details(
        resources.pool_fps[resources.fp_rows[window]], resources.train_fps[structures[known]], values[known],
    )
    n = len(window)
    features = mass_features(pool, resources.formulas, window, mass)
    entropy = library.candidate_scores(window, query_rows, allowed, ENTROPY)
    features.update({
        "lib_entropy": entropy,
        "lib_cosine": library.candidate_scores(window, query_rows, allowed, COSINE),
        "analog_score": details[:, 0], "analog_similarity": details[:, 1], "analog_tanimoto": details[:, 2],
        **fingerprint_features(bits, probabilities),
        "heavy_atoms": np.array([heavy_atoms(f) for f in resources.formulas[window]], np.float32),
        "n_queries": np.full(n, len(query_rows), np.float32),
        "positive_share": np.full(n, positive_share, np.float32),
        "best_library": np.full(n, entropy.max(), np.float32),
        "best_analog": np.full(n, analog_sims.max(), np.float32),
    })
    return features


def mean_fingerprint_probabilities(
    model, rows_of: dict[str, np.ndarray], offsets: np.ndarray, mz: np.ndarray, intensity: np.ndarray,
    meta_features: np.ndarray, device: str = "cpu", chunk: int = 4000,
) -> dict[str, np.ndarray]:
    """Mean predicted bit probabilities over the query spectra of each molecule (spectra predicted chunk by chunk)."""
    from src.fp_model import predict_query_spectra

    means, ids = {}, list(rows_of)
    for first in range(0, len(ids), chunk // 8):
        part = ids[first:first + chunk // 8]
        rows = np.concatenate([rows_of[m] for m in part]).astype(np.int64)
        predicted = predict_query_spectra(model, rows, offsets, mz, intensity, meta_features, device=device)
        cut = np.cumsum([len(rows_of[m]) for m in part])[:-1]
        for molecule_id, block in zip(part, np.split(predicted, cut)):
            means[molecule_id] = block.mean(axis=0)
    return means


def scenario_frame(
    resources: Resources, molecules: pl.DataFrame, rows_of: dict[str, np.ndarray], allowed: np.ndarray,
    truth_keys: dict[str, str], mean_probabilities: dict[str, np.ndarray], positive_row: np.ndarray,
    scenario: str, split: str,
) -> pl.DataFrame:
    """Features and labels for every molecule of `molecules` (molecule_id, mass) under one library mask."""
    all_rows = np.concatenate([rows_of[m] for m in molecules["molecule_id"]])
    ref_rows, sims = resources.analog.search(all_rows, allowed)
    pool = resources.pool
    cached = resources.match_key_of
    frames, start = [], 0
    for molecule_id, mass in molecules.select("molecule_id", "mass").iter_rows():
        rows = rows_of[molecule_id]
        at = slice(start, start + len(rows))
        start += len(rows)
        window = pool.window(mass)
        if len(window) == 0:
            continue
        features = molecule_features(
            resources, window, mass, rows, allowed, ref_rows[at], sims[at], mean_probabilities[molecule_id], float(positive_row[rows].mean()),
        )
        keys = [cached.get(k, k) for k in pool.keys[window]]
        frames.append(pl.DataFrame({
            "molecule_id": molecule_id, "scenario": scenario, "split": split, "pool_idx": window,
            "label": np.array([k == truth_keys[molecule_id] for k in keys], np.int8),
            "mass_error": (pool.masses[window] - mass).astype(np.float32),
            **features,
        }))
    return pl.concat(frames)


def scenario_weights(frame: pl.DataFrame, class1_share: float = CLASS1_SHARE) -> dict[str, float]:
    """Weight of a training group by scenario: class 1 groups together carry `class1_share` of the total weight,
    class 2 groups weigh 1 each. With a single scenario in the frame every group weighs 1."""
    groups = frame.group_by("scenario", "molecule_id").len().group_by("scenario").len()
    counts = dict(zip(groups["scenario"], groups["len"]))
    if "class1" not in counts or "class2" not in counts:
        return {scenario: 1.0 for scenario in counts}
    return {"class1": class1_share / (1 - class1_share) * counts["class2"] / counts["class1"], "class2": 1.0}


def train_ranker(
    frame: pl.DataFrame, features: list[str], stop_structures: set[str], seed: int = SEED, rounds: int = 2000,
    class1_share: float = CLASS1_SHARE,
) -> lgb.Booster:
    """LightGBM lambdarank, one group per (molecule, scenario), class 1 weighted to `class1_share` of the total weight.
    Molecules in `stop_structures` are used for early stopping. Molecules without a positive candidate carry no signal
    and are left out."""
    frame = frame.filter(pl.col("label").sum().over("molecule_id", "scenario") > 0).sort("scenario", "molecule_id")
    weight_of = scenario_weights(frame, class1_share)
    is_stop = frame["molecule_id"].is_in(pl.Series(sorted(stop_structures), dtype=pl.String).implode())

    def dataset(part: pl.DataFrame) -> lgb.Dataset:
        sizes = part.group_by("scenario", "molecule_id", maintain_order=True).agg(pl.len()).with_columns(
            pl.col("scenario").replace_strict(weight_of, return_dtype=pl.Float64).alias("weight"),
        )
        return lgb.Dataset(
            part.select(features).to_numpy(), part["label"].to_numpy(), group=sizes["len"].to_numpy(),
            weight=np.repeat(sizes["weight"].to_numpy(), sizes["len"].to_numpy()), feature_name=features,
        )

    train, stop = dataset(frame.filter(~is_stop)), dataset(frame.filter(is_stop))
    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": EVAL_AT, "seed": seed, "verbosity": -1}
    return lgb.train(
        params, train, num_boost_round=rounds, valid_sets=[stop],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def rank_frame(pool: CandidatePool, frame: pl.DataFrame, scores: np.ndarray, k: int = 25) -> dict[str, list[str]]:
    """Top-k matching keys of each molecule of the frame: score descending, then mass error, one per matching key."""
    frame = frame.with_columns(pl.Series("rank_score", scores)).with_row_index("at")
    predictions = {}
    for (molecule_id,), part in frame.group_by("molecule_id", maintain_order=True):
        order = np.lexsort((np.abs(part["mass_error"].to_numpy()), -part["rank_score"].to_numpy()))
        predictions[molecule_id] = pool.keys_of(top_unique(pool, part["pool_idx"].to_numpy()[order], k)).tolist()
    return predictions


def rule_scores(frame: pl.DataFrame, threshold: float = 0.7) -> np.ndarray:
    """Score whose descending order is the T-011 rule (library >= threshold first, then analog score)."""
    library = frame["lib_entropy"].to_numpy()
    return np.where(library >= threshold, 2.0 + library, frame["analog_score"].to_numpy())


def evaluate_scores(
    pool: CandidatePool, frame: pl.DataFrame, scores: np.ndarray, truth_keys: dict[str, str],
) -> dict[str, float]:
    predictions = rank_frame(pool, frame, scores)
    return evaluate_keys({m: truth_keys[m] for m in predictions}, predictions)
