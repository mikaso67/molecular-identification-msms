"""Final ranking of the kernel: library tier first, then ranker v4 for every other candidate.

One code path for the Kaggle kernel and the parity check: the features of the candidates of a molecule
(top 200 of the v3 rule order) and the order built from them.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.analogs import (
    AnalogSearch,
    analog_score_details,
    neutral_masses,
    pool_fingerprint_rows,
    strongest_analogs,
    structure_rows,
)
from src.candidates import CandidatePool, top_unique
from src.fp_model import NUM_META_FEATURES, bernoulli_log_likelihood, extract_metadata_features, predict_molecules
from src.library_search import HYBRID_THRESHOLD, LibrarySearch, ReferenceIndex
from src.spectra import COSINE, ENTROPY

CANDIDATE_CAP = 200
TIER_THRESHOLD = HYBRID_THRESHOLD


@dataclass
class ScoringContext:
    """Everything the features of a molecule are computed from. Library rows come first, extra rows
    (the test spectra of the kernel) follow and are never allowed as references."""

    pool: CandidatePool
    fp_rows: np.ndarray
    pool_fps: np.ndarray
    train_fps: np.ndarray
    structure_of_row: np.ndarray
    library: LibrarySearch
    analog: AnalogSearch
    neutral: np.ndarray

    @classmethod
    def build(
        cls, store: dict[str, np.ndarray], library_meta: pl.DataFrame, extra_meta: pl.DataFrame | None,
        pool_table: pl.DataFrame, pool: CandidatePool, structures: pl.DataFrame,
        pool_fps: np.ndarray, train_fps: np.ndarray,
    ) -> "ScoringContext":
        """library_meta: inchikey14, ionization_mode, adduct, precursor_mz of the library rows.
        extra_meta: ionization_mode, adduct, precursor_mz of the rows after them, or None."""
        index = ReferenceIndex(library_meta["inchikey14"], library_meta["ionization_mode"])
        spectra = library_meta.select("ionization_mode", "adduct", "precursor_mz")
        if extra_meta is not None:
            index.row_mode = np.concatenate([index.row_mode, (extra_meta["ionization_mode"] == "positive").cast(pl.Int8).to_numpy()])
            spectra = pl.concat([spectra, extra_meta.select(spectra.columns)])
        precursor = spectra["precursor_mz"].to_numpy().astype(np.float64)
        neutral = neutral_masses(precursor, spectra["adduct"], spectra["ionization_mode"])
        fp_rows = pool_fingerprint_rows(pool_table)
        assert len(fp_rows) == len(pool)
        return cls(
            pool=pool, fp_rows=fp_rows, pool_fps=pool_fps, train_fps=train_fps,
            structure_of_row=structure_rows(library_meta["inchikey14"], structures),
            library=LibrarySearch(store, index, pool),
            analog=AnalogSearch(store, precursor, neutral, (spectra["ionization_mode"] == "positive").to_numpy()),
            neutral=neutral,
        )

    def molecule_mass(self, rows: np.ndarray) -> float:
        return float(np.median(self.neutral[rows]))


def predict_fingerprints(
    model_path, rows_by_molecule: dict, store: dict[str, np.ndarray], meta: pl.DataFrame, device: str | None = None,
) -> dict[str, np.ndarray]:
    """Mean predicted bit probabilities per molecule. meta follows the rows of the store (instrument_type,
    collision_energy_ev, adduct, precursor_mz, ionization_mode); only the requested rows are read from it."""
    needed = np.unique(np.concatenate([np.asarray(rows, dtype=np.int64) for rows in rows_by_molecule.values()]))
    features = np.zeros((len(store["offsets"]) - 1, NUM_META_FEATURES), np.float32)
    features[needed] = extract_metadata_features(meta[needed])
    return predict_molecules(
        model_path, rows_by_molecule, offsets=store["offsets"], mz=store["mz"], intensity=store["intensity"],
        meta_features=features, device=device,
    )


def candidate_features(
    ctx: ScoringContext, rows: np.ndarray, allowed: np.ndarray, fp_probs: np.ndarray,
    analog_rows: np.ndarray, analog_sims: np.ndarray,
) -> pl.DataFrame | None:
    """Features of the top 200 candidates of a molecule in v3 rule order, None when the 10 ppm window is empty.

    rows: store rows of the molecule's spectra. allowed: reference rows. analog_rows, analog_sims: result of
    `AnalogSearch.search(rows, allowed)`, (spectra, kept)."""
    mass = ctx.molecule_mass(rows)
    window = ctx.pool.window(mass)
    if len(window) == 0:
        return None
    lib_entropy = ctx.library.candidate_scores(window, rows, allowed, ENTROPY)
    lib_cosine = ctx.library.candidate_scores(window, rows, allowed, COSINE)

    analog_structures, values = strongest_analogs(analog_rows.ravel(), analog_sims.ravel(), ctx.structure_of_row)
    known = analog_structures >= 0
    details = analog_score_details(ctx.pool_fps[ctx.fp_rows[window]], ctx.train_fps[analog_structures[known]], values[known])

    v3_score = np.where(lib_entropy >= TIER_THRESHOLD, 2.0 + lib_entropy, details[:, 0])
    mass_error = (ctx.pool.masses[window] - mass).astype(np.float32)
    abs_mass_error = np.abs(mass_error)
    kept = np.lexsort((ctx.pool.keys[window], abs_mass_error, -v3_score))[:CANDIDATE_CAP]
    candidates = window[kept]
    n = len(candidates)

    bits = np.unpackbits(ctx.pool_fps[ctx.fp_rows[candidates]], axis=1).astype(np.float32)
    abs_ppm = (abs_mass_error[kept] / mass * 1e6).astype(np.float32)
    return pl.DataFrame({
        "pool_idx": candidates,
        "mass_error": mass_error[kept],
        "lib_entropy": lib_entropy[kept],
        "lib_cosine": lib_cosine[kept],
        "analog_score": details[kept, 0],
        "analog_similarity": details[kept, 1],
        "analog_tanimoto": details[kept, 2],
        "fp_bernoulli": bernoulli_log_likelihood(fp_probs, bits),
        "abs_ppm_error": abs_ppm,
        "rank_v3": np.arange(1, n + 1, dtype=np.float32),
        "rank_mass": np.argsort(np.argsort(abs_ppm, kind="stable"), kind="stable").astype(np.float32) + 1,
        "best_library": np.full(n, float(lib_entropy.max()), dtype=np.float32),
        "best_analog": np.full(n, float(analog_sims.max()) if analog_sims.size else 0.0, dtype=np.float32),
        "window_size": np.full(n, len(window), dtype=np.float32),
    })


def tier_ranker_order(frame: pl.DataFrame, booster) -> np.ndarray:
    """Row order of the frame: library tier (entropy >= 0.7, similarity descending), then the other
    candidates by ranker score. Ties go to the smaller mass error, then to the v3 rule order."""
    scores = booster.predict(frame.select(booster.feature_name()).to_numpy())
    mass_error = np.abs(frame["mass_error"].to_numpy())
    lib_entropy = frame["lib_entropy"].to_numpy()
    tier = np.flatnonzero(lib_entropy >= TIER_THRESHOLD)
    rest = np.flatnonzero(lib_entropy < TIER_THRESHOLD)
    tier = tier[np.lexsort((mass_error[tier], -lib_entropy[tier]))]
    rest = rest[np.lexsort((mass_error[rest], -scores[rest]))]
    return np.concatenate([tier, rest])


def ranked_candidates(
    ctx: ScoringContext, booster, rows: np.ndarray, allowed: np.ndarray, fp_probs: np.ndarray,
    analog_rows: np.ndarray, analog_sims: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    """Pool indices of the top 200 candidates in final order and the size of the library tier at the front,
    None when the 10 ppm window is empty."""
    frame = candidate_features(ctx, rows, allowed, fp_probs, analog_rows, analog_sims)
    if frame is None:
        return None
    ordered = frame["pool_idx"].to_numpy()[tier_ranker_order(frame, booster)]
    return ordered, int((frame["lib_entropy"].to_numpy() >= TIER_THRESHOLD).sum())


def rank_molecule(
    ctx: ScoringContext, booster, rows: np.ndarray, allowed: np.ndarray, fp_probs: np.ndarray,
    analog_rows: np.ndarray, analog_sims: np.ndarray, k: int = 25,
) -> np.ndarray | None:
    """Pool indices of the top k (one per matching key), None when the 10 ppm window is empty."""
    ranked = ranked_candidates(ctx, booster, rows, allowed, fp_probs, analog_rows, analog_sims)
    return None if ranked is None else top_unique(ctx.pool, ranked[0], k)
