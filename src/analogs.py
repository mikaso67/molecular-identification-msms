"""Analog channel: candidates that look like library molecules whose spectra resemble the query spectra.

For a query spectrum, the KEPT library spectra of the same ionization mode within MASS_WINDOW Da with the
largest modified cosine are found exactly: inverted indexes of the peaks and of the neutral losses (0.02 Da
bins) give an upper bound of the cosine of every spectrum, exact cosines are computed by decreasing bound
and the scan stops when no remaining bound can enter the top. A candidate scores max over kept analogs of
similarity^3 * Tanimoto(candidate, analog structure).
"""

import numpy as np
import polars as pl
from numba import njit, prange

from src.candidates import top_unique
from src.chem import ADDUCTS
from src.spectra import TOLERANCE

DEFAULT_ADDUCT = {"positive": "[M+H]+", "negative": "[M-H]-"}
MASS_WINDOW = 200.0
KEPT = 200
BIN_WIDTH = 0.02
BIN_MARGIN = 0.001
BOUND_SLACK = 1e-4
MAX_VALUE = 2500.0
LOSS_OFFSET = 1.0
N_BINS = int((MAX_VALUE + LOSS_OFFSET) / BIN_WIDTH)
SIMILARITY_POWER = 3
TANIMOTO_CHUNK = 512


def neutral_masses(precursor_mz: np.ndarray, adduct: pl.Series, ionization_mode: pl.Series) -> np.ndarray:
    """Neutral mass of every spectrum; an unknown adduct falls back to the default adduct of its mode."""
    shift = {name: value[1] for name, value in ADDUCTS.items()}
    count = {name: float(value[0]) for name, value in ADDUCTS.items()}
    fallback_shift = {mode: ADDUCTS[name][1] for mode, name in DEFAULT_ADDUCT.items()}
    fallback_count = {mode: float(ADDUCTS[name][0]) for mode, name in DEFAULT_ADDUCT.items()}
    adduct_shift = adduct.replace_strict(shift, default=None, return_dtype=pl.Float64)
    adduct_count = adduct.replace_strict(count, default=None, return_dtype=pl.Float64)
    mode_shift = ionization_mode.replace_strict(fallback_shift, default=None, return_dtype=pl.Float64)
    mode_count = ionization_mode.replace_strict(fallback_count, default=None, return_dtype=pl.Float64)
    total_shift = adduct_shift.fill_null(mode_shift).to_numpy()
    total_count = adduct_count.fill_null(mode_count).to_numpy()
    return (np.asarray(precursor_mz, dtype=np.float64) - total_shift) / total_count


@njit(cache=True)
def _aligned_pairs(a_mz, b_mz, offset, tolerance):
    """Index pairs (i, j) with |a_mz[i] - (b_mz[j] + offset)| <= tolerance, both lists sorted."""
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] + offset < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] + offset <= a_mz[i] + tolerance:
            count += 1
            j += 1
    pair_a = np.empty(count, np.int64)
    pair_b = np.empty(count, np.int64)
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] + offset < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] + offset <= a_mz[i] + tolerance:
            pair_a[count], pair_b[count] = i, j
            count += 1
            j += 1
    return pair_a, pair_b


@njit(cache=True)
def modified_cosine(a_mz, a_int, b_mz, b_int, shift, tolerance):
    """Modified cosine of two cleaned spectra: a peak of a matches a peak of b directly or after
    moving b by shift (precursor m/z of a minus that of b). One-to-one, greedy by intensity product."""
    direct_a, direct_b = _aligned_pairs(a_mz, b_mz, 0.0, tolerance)
    moved_a, moved_b = _aligned_pairs(a_mz, b_mz, shift, tolerance)
    pair_a = np.concatenate((direct_a, moved_a))
    pair_b = np.concatenate((direct_b, moved_b))
    product = np.empty(len(pair_a), np.float64)
    for p in range(len(pair_a)):
        product[p] = a_int[pair_a[p]] * b_int[pair_b[p]]
    used_a = np.zeros(len(a_mz), np.bool_)
    used_b = np.zeros(len(b_mz), np.bool_)
    total = 0.0
    for p in np.argsort(-product, kind="mergesort"):
        if not used_a[pair_a[p]] and not used_b[pair_b[p]]:
            used_a[pair_a[p]] = True
            used_b[pair_b[p]] = True
            total += product[p]
    return min(total, 1.0)


@njit(cache=True)
def _peak_bin(mz_value, precursor, loss):
    """Fine bin of a peak, or of its neutral loss (shifted by LOSS_OFFSET: peaks may sit above the precursor); -1 when out of range."""
    value = precursor - mz_value + LOSS_OFFSET if loss else mz_value
    if value < 0.0:
        return -1
    bin_id = int(value / BIN_WIDTH)
    return bin_id if bin_id < N_BINS else -1


@njit(cache=True)
def build_postings(mz, intensity, offsets, rows, precursor, loss):
    """Inverted index of the spectra `rows` (a block sorted by mass): for each bin, the positions in
    the block of the spectra with a peak there, ascending, and the intensities quantized upwards
    (ceil to 1/255), so that bounds computed from them never fall below the exact value."""
    start = np.zeros(N_BINS + 1, np.int64)
    for p in range(len(rows)):
        row = rows[p]
        for k in range(offsets[row], offsets[row + 1]):
            bin_id = _peak_bin(mz[k], precursor[row], loss)
            if bin_id >= 0:
                start[bin_id + 1] += 1
    start = np.cumsum(start)
    fill = start[:-1].copy()
    position = np.empty(start[-1], np.int32)
    value = np.empty(start[-1], np.uint8)
    for p in range(len(rows)):
        row = rows[p]
        for k in range(offsets[row], offsets[row + 1]):
            bin_id = _peak_bin(mz[k], precursor[row], loss)
            if bin_id >= 0:
                position[fill[bin_id]] = p
                value[fill[bin_id]] = min(255, max(1, int(np.ceil(intensity[k] * 255.0))))
                fill[bin_id] += 1
    return start, position, value


@njit(cache=True)
def _add_postings(acc, lo, hi, start, position, value, bin_id, weight):
    first = start[bin_id] + np.searchsorted(position[start[bin_id]:start[bin_id + 1]], lo)
    last = start[bin_id] + np.searchsorted(position[start[bin_id]:start[bin_id + 1]], hi)
    for e in range(first, last):
        acc[position[e] - lo] += weight * value[e]


@njit(cache=True)
def _accumulate(acc, lo, hi, start, position, value, q_mz, q_int, precursor, loss, tolerance):
    """Add to acc, for every block spectrum in [lo, hi), the sum of the intensity products of the query peaks with
    the library peaks (direct, or neutral loss) that can match within the tolerance: an upper bound of the
    modified cosine. A query peak counts in every bin that can hold a matching library peak."""
    reach = tolerance + BIN_MARGIN
    for k in range(len(q_mz)):
        value_at = precursor - q_mz[k] + LOSS_OFFSET if loss else q_mz[k]
        if value_at + reach < 0.0:
            continue
        first = max(0, int((value_at - reach) / BIN_WIDTH))
        last = min(N_BINS - 1, int((value_at + reach) / BIN_WIDTH))
        for bin_id in range(first, last + 1):
            _add_postings(acc, lo, hi, start, position, value, bin_id, q_int[k] / 255.0)


@njit(cache=True)
def _worst_slot(top_value, top_row, filled):
    """Slot of the weakest kept spectrum: lowest similarity, and among equals the highest row index."""
    worst = 0
    for t in range(1, filled):
        if top_value[t] < top_value[worst] or (top_value[t] == top_value[worst] and top_row[t] > top_row[worst]):
            worst = t
    return worst


@njit(cache=True)
def _exact_top(acc, allowed, lo, rows, mz, intensity, offsets, precursor, query, kept, tolerance):
    """The `kept` allowed block spectra with the largest modified cosine to the query (ties: lower row first).
    acc holds an upper bound of the cosine of every spectrum of the window; exact cosines are computed by decreasing
    bound, and the scan stops when the next bound cannot enter the top."""
    count = 0
    for j in range(len(acc)):
        if acc[j] > 0 and allowed[lo + j]:
            count += 1
    candidates = np.empty(count, np.int64)
    bounds = np.empty(count, np.float32)
    count = 0
    for j in range(len(acc)):
        if acc[j] > 0 and allowed[lo + j]:
            candidates[count] = j
            bounds[count] = acc[j]
            count += 1
    order = np.argsort(-bounds, kind="mergesort")
    q_mz = mz[offsets[query]:offsets[query + 1]].astype(np.float64)
    q_int = intensity[offsets[query]:offsets[query + 1]]
    top_value = np.full(kept, -1.0, np.float32)
    top_row = np.full(kept, -1, np.int64)
    filled = 0
    worst = 0
    for index in order:
        if filled == kept and min(bounds[index], 1.0) + BOUND_SLACK < top_value[worst]:
            break
        ref = rows[lo + candidates[index]]
        value = np.float32(modified_cosine(
            q_mz, q_int, mz[offsets[ref]:offsets[ref + 1]].astype(np.float64),
            intensity[offsets[ref]:offsets[ref + 1]], precursor[query] - precursor[ref], tolerance,
        ))
        if value <= 0:
            continue
        if filled < kept:
            top_value[filled] = value
            top_row[filled] = ref
            filled += 1
            if filled == kept:
                worst = _worst_slot(top_value, top_row, filled)
        elif value > top_value[worst] or (value == top_value[worst] and ref < top_row[worst]):
            top_value[worst] = value
            top_row[worst] = ref
            worst = _worst_slot(top_value, top_row, filled)
    by_row = np.argsort(top_row[:filled], kind="mergesort")
    by_value = np.argsort(-top_value[:filled][by_row], kind="mergesort")
    final = by_row[by_value]
    out_rows = np.full(kept, -1, np.int64)
    out_value = np.zeros(kept, np.float32)
    out_rows[:filled] = top_row[:filled][final]
    out_value[:filled] = top_value[:filled][final]
    return out_rows, out_value


@njit(parallel=True, cache=True)
def search_block(
    q_rows, q_lo, q_hi, mz, intensity, offsets, precursor, rows, allowed,
    d_start, d_position, d_value, l_start, l_position, l_value, tolerance, kept,
):
    """For each query spectrum, its `kept` best allowed block spectra by modified cosine (exact search).
    Returns library rows (-1 when absent) and similarities, shape (queries, kept)."""
    out_rows = np.full((len(q_rows), kept), -1, np.int64)
    out_sim = np.zeros((len(q_rows), kept), np.float32)
    for i in prange(len(q_rows)):
        query = q_rows[i]
        q_mz = mz[offsets[query]:offsets[query + 1]]
        q_int = intensity[offsets[query]:offsets[query + 1]]
        acc = np.zeros(q_hi[i] - q_lo[i], np.float32)
        _accumulate(acc, q_lo[i], q_hi[i], d_start, d_position, d_value, q_mz, q_int, precursor[query], False, tolerance)
        _accumulate(acc, q_lo[i], q_hi[i], l_start, l_position, l_value, q_mz, q_int, precursor[query], True, tolerance)
        out_rows[i], out_sim[i] = _exact_top(
            acc, allowed, q_lo[i], rows, mz, intensity, offsets, precursor, query, kept, tolerance,
        )
    return out_rows, out_sim


@njit(parallel=True, cache=True)
def exact_similarities(query, positions, mz, intensity, offsets, precursor, rows, tolerance):
    """Modified cosine of one query spectrum to the block spectra at `positions` (no prefilter)."""
    out = np.zeros(len(positions), np.float32)
    q_mz = mz[offsets[query]:offsets[query + 1]].astype(np.float64)
    q_int = intensity[offsets[query]:offsets[query + 1]]
    for t in prange(len(positions)):
        ref = rows[positions[t]]
        out[t] = modified_cosine(
            q_mz, q_int, mz[offsets[ref]:offsets[ref + 1]].astype(np.float64),
            intensity[offsets[ref]:offsets[ref + 1]], precursor[query] - precursor[ref], tolerance,
        )
    return out


class ModeBlock:
    """Library spectra of one ionization mode sorted by neutral mass, with the two inverted indexes."""

    def __init__(self, store: dict[str, np.ndarray], precursor: np.ndarray, neutral: np.ndarray, rows: np.ndarray):
        self.rows = rows[np.argsort(neutral[rows], kind="stable")].astype(np.int64)
        self.masses = neutral[self.rows]
        peaks = (store["mz"], store["intensity"], store["offsets"], self.rows, precursor)
        self.direct = build_postings(*peaks, False)
        self.loss = build_postings(*peaks, True)

    def windows(self, masses: np.ndarray, width: float = MASS_WINDOW) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.searchsorted(self.masses, masses - width, side="left").astype(np.int64),
            np.searchsorted(self.masses, masses + width, side="right").astype(np.int64),
        )


class AnalogSearch:
    """Best library analogs of query spectra under a mask of the allowed reference rows."""

    def __init__(self, store: dict[str, np.ndarray], precursor: np.ndarray, neutral: np.ndarray, positive: np.ndarray):
        """positive: boolean array over the library rows, True for positive ionization mode."""
        self.store = {name: np.asarray(array) for name, array in store.items()}
        self.precursor, self.neutral, self.positive = precursor, neutral, positive
        self.blocks: dict[bool, ModeBlock] = {}

    def block(self, positive: bool) -> ModeBlock:
        if positive not in self.blocks:
            rows = np.flatnonzero(self.positive == positive)
            self.blocks[positive] = ModeBlock(self.store, self.precursor, self.neutral, rows)
        return self.blocks[positive]

    def search(self, query_rows: np.ndarray, allowed: np.ndarray, kept: int = KEPT, chunk: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        """Library rows and modified cosines of the best analogs of each query spectrum, (queries, kept)."""
        query_rows = np.asarray(query_rows, dtype=np.int64)
        out_rows = np.full((len(query_rows), kept), -1, np.int64)
        out_sim = np.zeros((len(query_rows), kept), np.float32)
        for positive in (True, False):
            at = np.flatnonzero(self.positive[query_rows] == positive)
            block = self.block(positive)
            allowed_sorted = allowed[block.rows]
            for first in range(0, len(at), chunk):
                part = at[first:first + chunk]
                rows = query_rows[part]
                lo, hi = block.windows(self.neutral[rows])
                out_rows[part], out_sim[part] = search_block(
                    rows, lo, hi, self.store["mz"], self.store["intensity"], self.store["offsets"], self.precursor,
                    block.rows, allowed_sorted, *block.direct, *block.loss, TOLERANCE, kept,
                )
        return out_rows, out_sim

    def exact_top(self, query: int, allowed: np.ndarray, top: int) -> tuple[np.ndarray, np.ndarray]:
        """Library rows and modified cosines of the `top` largest ones over every allowed spectrum in the window."""
        block = self.block(bool(self.positive[query]))
        lo, hi = block.windows(self.neutral[[query]])
        positions = np.arange(lo[0], hi[0])
        positions = positions[allowed[block.rows[positions]]]
        sims = exact_similarities(
            query, positions, self.store["mz"], self.store["intensity"], self.store["offsets"], self.precursor,
            block.rows, TOLERANCE,
        )
        found = block.rows[positions]
        best = np.lexsort((found, -sims))[:top]
        return found[best], sims[best]


def strongest_analogs(ref_rows: np.ndarray, sims: np.ndarray, structure_of_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Structures behind the kept analog spectra of one molecule and their best similarity."""
    present = ref_rows >= 0
    structures, values = structure_of_row[ref_rows[present]], sims[present]
    order = np.lexsort((-values, structures))
    structures, values = structures[order], values[order]
    unique, first = np.unique(structures, return_index=True)
    return unique, values[first]


def tanimoto_matrix(candidates: np.ndarray, analogs: np.ndarray) -> np.ndarray:
    """Tanimoto between every packed fingerprint of `candidates` and of `analogs`, (n candidates, n analogs)."""
    left = np.unpackbits(candidates, axis=1).astype(np.float32)
    right = np.unpackbits(analogs, axis=1).astype(np.float32)
    shared = left @ right.T
    union = left.sum(axis=1)[:, None] + right.sum(axis=1)[None, :] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def analog_scores(candidate_fps: np.ndarray, analog_fps: np.ndarray, analog_sims: np.ndarray) -> np.ndarray:
    """Score of each candidate: max over analogs of similarity^3 * Tanimoto, 0 without analogs."""
    scores = np.zeros(len(candidate_fps), np.float32)
    weights = analog_sims.astype(np.float32) ** SIMILARITY_POWER
    for first in range(0, len(analog_fps), TANIMOTO_CHUNK):
        part = slice(first, first + TANIMOTO_CHUNK)
        scores = np.maximum(scores, (tanimoto_matrix(candidate_fps, analog_fps[part]) * weights[part]).max(axis=1))
    return scores


def analog_score_details(candidate_fps: np.ndarray, analog_fps: np.ndarray, analog_sims: np.ndarray) -> np.ndarray:
    """Per candidate: analog score, similarity of the analog that gives it, Tanimoto to that analog, (n, 3).
    The score is the one of `analog_scores`; without analogs everything is 0."""
    details = np.zeros((len(candidate_fps), 3), np.float32)
    weights = analog_sims.astype(np.float32) ** SIMILARITY_POWER
    for first in range(0, len(analog_fps), TANIMOTO_CHUNK):
        part = slice(first, first + TANIMOTO_CHUNK)
        tanimoto = tanimoto_matrix(candidate_fps, analog_fps[part])
        weighted = tanimoto * weights[part]
        at = weighted.argmax(axis=1)
        best = weighted[np.arange(len(at)), at]
        better = best > details[:, 0]
        details[better, 0] = best[better]
        details[better, 1] = analog_sims[part][at[better]]
        details[better, 2] = tanimoto[np.arange(len(at)), at][better]
    return details


def pool_fingerprint_rows(pool_structures: pl.DataFrame) -> np.ndarray:
    """Row of pool_fps.npy (the row of candidate_pool.parquet) of each CandidatePool index.
    CandidatePool sorts the pool by mass, while the fingerprints follow the parquet order."""
    ordered = pool_structures.with_row_index("fp_row").drop_nulls("exact_mass").sort("exact_mass", "inchikey14")
    return ordered["fp_row"].to_numpy().astype(np.int64)


def structure_rows(library_keys: pl.Series, train_structures: pl.DataFrame) -> np.ndarray:
    """Row of train_structures (and of train_fps.npy) of each library spectrum, -1 when absent."""
    lookup = train_structures.select("inchikey14").with_row_index("structure_row")
    joined = pl.DataFrame({"inchikey14": library_keys}).join(lookup, on="inchikey14", how="left", maintain_order="left")
    return joined["structure_row"].fill_null(-1).to_numpy().astype(np.int64)


def molecule_analog_scores(
    window: np.ndarray, fp_rows: np.ndarray, ref_rows: np.ndarray, sims: np.ndarray,
    structure_of_row: np.ndarray, pool_fps: np.ndarray, train_fps: np.ndarray,
) -> np.ndarray:
    """Analog score of each candidate of the window, from the kept analogs of all the molecule's spectra."""
    structures, values = strongest_analogs(ref_rows.ravel(), sims.ravel(), structure_of_row)
    known = structures >= 0
    return analog_scores(pool_fps[fp_rows[window]], train_fps[structures[known]], values[known])


def rank_by_analog_score(pool, window: np.ndarray, scores: np.ndarray, mass: float, k: int = 25) -> np.ndarray:
    """Pool indices of the top k: analog score descending, then mass error, one per matching key."""
    order = np.lexsort((np.abs(pool.masses[window] - mass), -scores))
    return top_unique(pool, window[order], k)
