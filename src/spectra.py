"""Spectrum cleaning, spectrum similarity and flat peak storage for the training spectra.

Every spectrum is cleaned once and stored as two flat float32 arrays plus offsets:
the peaks of spectrum i are mz[offsets[i]:offsets[i + 1]], sorted by m/z, with
square-rooted intensities scaled to unit L2 norm.
"""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

PRECURSOR_MARGIN = 0.5
MIN_RELATIVE_INTENSITY = 0.01
MAX_PEAKS = 100
TOLERANCE = 0.01
COSINE, ENTROPY = 0, 1
SIMILARITIES = {"cosine": COSINE, "entropy": ENTROPY}
STORE_FILES = ("mz", "intensity", "offsets")


@njit(cache=True)
def clean_spectrum(mz, intensity, precursor_mz):
    """Drop peaks above precursor + 0.5, keep >= 1% of the base peak and the 100 most intense,
    take the square root of the intensities and scale them to unit L2 norm. Sorted by m/z."""
    keep = mz <= precursor_mz + PRECURSOR_MARGIN
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) == 0 or intensity.max() <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = intensity >= MIN_RELATIVE_INTENSITY * intensity.max()
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > MAX_PEAKS:
        top = np.argsort(-intensity, kind="mergesort")[:MAX_PEAKS]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz, kind="mergesort")
    mz, intensity = mz[order], np.sqrt(intensity[order])
    intensity = intensity / np.sqrt(np.sum(intensity * intensity))
    return mz.astype(np.float32), intensity.astype(np.float32)


@njit(cache=True)
def match_peaks(a_mz, a_int, b_mz, b_int, tolerance):
    """Greedy one-to-one matching: candidate pairs within the tolerance, taken by decreasing
    product of intensities. Returns the matched indices in a and in b."""
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] <= a_mz[i] + tolerance:
            count += 1
            j += 1
    pair_a = np.empty(count, np.int64)
    pair_b = np.empty(count, np.int64)
    product = np.empty(count, np.float64)
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] <= a_mz[i] + tolerance:
            pair_a[count], pair_b[count], product[count] = i, j, a_int[i] * b_int[j]
            count += 1
            j += 1
    used_a = np.zeros(len(a_mz), np.bool_)
    used_b = np.zeros(len(b_mz), np.bool_)
    out_a = np.empty(count, np.int64)
    out_b = np.empty(count, np.int64)
    kept = 0
    for p in np.argsort(-product, kind="mergesort"):
        if not used_a[pair_a[p]] and not used_b[pair_b[p]]:
            used_a[pair_a[p]] = True
            used_b[pair_b[p]] = True
            out_a[kept], out_b[kept] = pair_a[p], pair_b[p]
            kept += 1
    return out_a[:kept], out_b[:kept]


@njit(cache=True)
def cosine_similarity(a_mz, a_int, b_mz, b_int, tolerance):
    """Cosine of two cleaned spectra (unit L2 norm), peaks matched greedily."""
    ia, ib = match_peaks(a_mz, a_int, b_mz, b_int, tolerance)
    total = 0.0
    for k in range(len(ia)):
        total += a_int[ia[k]] * b_int[ib[k]]
    return min(total, 1.0)


@njit(cache=True)
def entropy_similarity(a_mz, a_int, b_mz, b_int, tolerance):
    """Spectral entropy similarity (Li et al., Nature Methods 2021) of two cleaned spectra.

    Intensities are rescaled to sum to 1, peaks are matched as for the cosine, and
    similarity = 1 - (2 S(mix) - S(a) - S(b)) / ln 4, which reduces to a sum over the matched peaks.
    """
    ia, ib = match_peaks(a_mz, a_int, b_mz, b_int, tolerance)
    sum_a, sum_b = a_int.sum(), b_int.sum()
    total = 0.0
    for k in range(len(ia)):
        x = a_int[ia[k]] / sum_a
        y = b_int[ib[k]] / sum_b
        total += (x + y) * np.log(x + y) - x * np.log(x) - y * np.log(y)
    return min(total / (2.0 * np.log(2.0)), 1.0)


@njit(cache=True)
def similarity(kind, a_mz, a_int, b_mz, b_int, tolerance):
    if kind == COSINE:
        return cosine_similarity(a_mz, a_int, b_mz, b_int, tolerance)
    return entropy_similarity(a_mz, a_int, b_mz, b_int, tolerance)


@njit(cache=True)
def clean_batch(mz, intensity, offsets, precursor_mz):
    """Clean every spectrum of a flat batch; returns the flat peaks and the new offsets."""
    n = len(offsets) - 1
    out_mz = np.empty(len(mz), np.float32)
    out_int = np.empty(len(mz), np.float32)
    new_offsets = np.zeros(n + 1, np.int64)
    filled = 0
    for i in range(n):
        lo, hi = offsets[i], offsets[i + 1]
        clean_mz, clean_int = clean_spectrum(mz[lo:hi], intensity[lo:hi], precursor_mz[i])
        out_mz[filled:filled + len(clean_mz)] = clean_mz
        out_int[filled:filled + len(clean_mz)] = clean_int
        filled += len(clean_mz)
        new_offsets[i + 1] = filled
    return out_mz[:filled], out_int[:filled], new_offsets


def _flatten(column) -> tuple[np.ndarray, np.ndarray]:
    """Flat float64 values and zero-based offsets of a list column."""
    lists = column.combine_chunks()
    offsets = lists.offsets.to_numpy().astype(np.int64)
    values = lists.values.to_numpy(zero_copy_only=False).astype(np.float64)[offsets[0]:offsets[-1]]
    return values, offsets - offsets[0]


def build_peak_store(train_path: Path, out_dir: Path) -> dict[str, np.ndarray]:
    """Clean the peaks of every spectrum of the train file, one row group at a time, and save them."""
    parquet = pq.ParquetFile(train_path)
    mzs, intensities, lengths = [], [], []
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
        mz_flat, mz_offsets = _flatten(table["ms2_mzs"])
        int_flat, int_offsets = _flatten(table["ms2_normalized_intensities"])
        assert np.array_equal(mz_offsets, int_offsets), "m/z and intensity lists differ in length"
        mz, inten, offsets = clean_batch(mz_flat, int_flat, mz_offsets, table["precursor_mz"].to_numpy())
        mzs.append(mz)
        intensities.append(inten)
        lengths.append(np.diff(offsets))
    store = {
        "mz": np.concatenate(mzs),
        "intensity": np.concatenate(intensities),
        "offsets": np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.int64),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, array in store.items():
        np.save(out_dir / f"peaks_{name}.npy", array)
    return store


def load_peak_store(out_dir: Path) -> dict[str, np.ndarray]:
    return {name: np.load(out_dir / f"peaks_{name}.npy") for name in STORE_FILES}
