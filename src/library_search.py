"""Library search: rank the candidates of a molecule by the similarity of its query spectra
to the training spectra of each candidate."""

import numpy as np
import polars as pl
from numba import njit, prange

from src.candidates import CandidatePool, top_unique
from src.spectra import ENTROPY, TOLERANCE, similarity

NO_REFERENCE = -1.0
HYBRID_THRESHOLD = 0.7


def hybrid_order(scores: np.ndarray, mass_errors: np.ndarray, keys: np.ndarray, threshold: float = HYBRID_THRESHOLD) -> np.ndarray:
    """Order of the candidates: similarity >= threshold first (similarity descending, then mass error),
    then every other candidate by mass error. Remaining ties are broken by inchikey14."""
    matched = np.flatnonzero(scores >= threshold)
    rest = np.flatnonzero(scores < threshold)
    matched = matched[np.lexsort((keys[matched], np.abs(mass_errors[matched]), -scores[matched]))]
    rest = rest[np.lexsort((keys[rest], np.abs(mass_errors[rest])))]
    return np.concatenate([matched, rest])


def library_analog_order(
    library_scores: np.ndarray, analog_scores: np.ndarray, mass_errors: np.ndarray, keys: np.ndarray,
    threshold: float = HYBRID_THRESHOLD,
) -> np.ndarray:
    """Candidates with a library similarity >= threshold first (similarity descending), then the others
    by analog score descending. Ties go to the smaller mass error, then to the inchikey14."""
    matched = library_scores >= threshold
    tier = np.where(matched, 0, 1)
    primary = np.where(matched, -library_scores, -analog_scores)
    return np.lexsort((keys, np.abs(mass_errors), primary, tier))


class ReferenceIndex:
    """Train rows grouped by structure, so the spectra of a candidate are one slice."""

    def __init__(self, inchikey14: pl.Series, ionization_mode: pl.Series):
        groups = (
            pl.DataFrame({"key": inchikey14}).with_row_index("row")
            .group_by("key").agg(pl.col("row")).sort("key").with_row_index("structure_id")
        )
        lengths = groups["row"].list.len().to_numpy()
        self.structures = groups.select("key", "structure_id")
        self.rows = groups["row"].explode().to_numpy().astype(np.int64)
        self.start = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self.row_mode = (ionization_mode == "positive").cast(pl.Int8).to_numpy()

    def structure_ids(self, keys: np.ndarray) -> np.ndarray:
        """Structure id of each inchikey14, -1 for structures without any training spectrum."""
        joined = pl.DataFrame({"key": keys}).join(self.structures, on="key", how="left")
        return joined["structure_id"].fill_null(-1).to_numpy().astype(np.int64)


@njit(parallel=True, cache=True)
def best_similarities(
    mz, intensity, offsets, query_rows, candidate_ids, start, rows, allowed, row_mode, tolerance, kind,
):
    """For each candidate: max over the query spectra of the best similarity to any allowed
    reference spectrum of the candidate with the same ionization mode, -1 without reference."""
    scores = np.full(len(candidate_ids), NO_REFERENCE)
    for c in prange(len(candidate_ids)):
        if candidate_ids[c] < 0:
            continue
        for slot in range(start[candidate_ids[c]], start[candidate_ids[c] + 1]):
            ref = rows[slot]
            if not allowed[ref]:
                continue
            ref_mz = mz[offsets[ref]:offsets[ref + 1]]
            ref_int = intensity[offsets[ref]:offsets[ref + 1]]
            for query in query_rows:
                if row_mode[query] != row_mode[ref]:
                    continue
                value = similarity(
                    kind, mz[offsets[query]:offsets[query + 1]], intensity[offsets[query]:offsets[query + 1]],
                    ref_mz, ref_int, tolerance,
                )
                scores[c] = max(scores[c], value)
    return scores


class LibrarySearch:
    def __init__(self, store: dict[str, np.ndarray], index: ReferenceIndex, pool: CandidatePool):
        self.store, self.index, self.pool = store, index, pool
        self.pool_ids = index.structure_ids(pool.keys)

    def candidate_scores(self, window: np.ndarray, query_rows: np.ndarray, allowed: np.ndarray, kind: int) -> np.ndarray:
        return best_similarities(
            self.store["mz"], self.store["intensity"], self.store["offsets"], query_rows.astype(np.int64),
            self.pool_ids[window], self.index.start, self.index.rows, allowed, self.index.row_mode, TOLERANCE, kind,
        )

    def rank(self, mass: float, query_rows: np.ndarray, allowed: np.ndarray, kind: int, k: int = 25) -> np.ndarray:
        """Pool indices of the top k candidates: score descending, then mass error, one per matching key."""
        window = self.pool.window(mass)
        scores = self.candidate_scores(window, query_rows, allowed, kind)
        order = np.lexsort((np.abs(self.pool.masses[window] - mass), -scores))
        return top_unique(self.pool, window[order], k)

    def rank_hybrid(self, mass: float, window: np.ndarray, scores: np.ndarray, threshold: float = HYBRID_THRESHOLD, k: int = 25) -> np.ndarray:
        """Top k of the hybrid rule, from the window and the scores of `candidate_scores` (entropy similarity)."""
        order = hybrid_order(scores, self.pool.masses[window] - mass, self.pool.keys[window], threshold)
        return top_unique(self.pool, window[order], k)

    def entropy_scores(self, mass: float, query_rows: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Window and entropy similarity of each candidate in it."""
        window = self.pool.window(mass)
        return window, self.candidate_scores(window, query_rows, allowed, ENTROPY)
