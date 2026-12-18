"""Candidate pool indexed by exact mass, and molecule-level mass estimation."""

import numpy as np
import polars as pl

from src.chem import neutral_mass
from src.match_keys import KeyCache

PPM_WINDOW = 10.0
LAZY_BLOCK = 50


class CandidatePool:
    def __init__(self, structures: pl.DataFrame, match_keys: pl.DataFrame | None = None, key_cache: KeyCache | None = None):
        """With key_cache, matching keys are looked up lazily instead of read from match_keys."""
        pool = structures.drop_nulls("exact_mass").sort("exact_mass", "inchikey14")
        if match_keys is not None:
            pool = pool.join(match_keys, on="inchikey14", how="left")
        self.key_cache = key_cache
        self.keys = pool["inchikey14"].to_numpy()
        self.match_keys = pool["match_key"].to_numpy() if "match_key" in pool.columns else self.keys
        self.smiles = pool["smiles"].to_numpy()
        self.masses = pool["exact_mass"].to_numpy()

    def __len__(self) -> int:
        return len(self.keys)

    def keys_of(self, idx: np.ndarray) -> np.ndarray:
        """Matching keys of the given pool indices (computed on demand with a key cache)."""
        if self.key_cache is None:
            return self.match_keys[idx]
        return np.array(self.key_cache.get_many(self.keys[idx], self.smiles[idx]), dtype=object)

    def window(self, mass: float, ppm: float = PPM_WINDOW) -> np.ndarray:
        """Indices of the structures within +/- ppm of the mass."""
        delta = mass * ppm * 1e-6
        lo = np.searchsorted(self.masses, mass - delta)
        hi = np.searchsorted(self.masses, mass + delta, side="right")
        return np.arange(lo, hi)


def molecule_masses(spectra: pl.DataFrame) -> pl.DataFrame:
    """Median neutral mass per molecule, over its spectra with a known adduct."""
    masses = [neutral_mass(mz, adduct) for mz, adduct in spectra.select("precursor_mz", "adduct").iter_rows()]
    return (
        spectra.select("molecule_id").with_columns(pl.Series("mass", masses, dtype=pl.Float64))
        .group_by("molecule_id").agg(pl.col("mass").median())
    )


def top_unique(pool: CandidatePool, ranked_idx: np.ndarray, k: int = 25) -> np.ndarray:
    """First k candidates with distinct matching keys, so no rank is wasted on a duplicate."""
    if pool.key_cache is not None:
        return _top_unique_lazy(pool, ranked_idx, k)
    _, first = np.unique(pool.match_keys[ranked_idx], return_index=True)
    return ranked_idx[np.sort(first)][:k]


def _top_unique_lazy(pool: CandidatePool, ranked_idx: np.ndarray, k: int) -> np.ndarray:
    """Same result as the eager version, asking for the keys of one block at a time."""
    seen, kept = set(), []
    for start in range(0, len(ranked_idx), LAZY_BLOCK):
        block = ranked_idx[start:start + LAZY_BLOCK]
        for idx, key in zip(block, pool.keys_of(block)):
            if key not in seen:
                seen.add(key)
                kept.append(idx)
                if len(kept) == k:
                    return np.array(kept)
    return np.array(kept, dtype=ranked_idx.dtype)


def rank_by_mass(pool: CandidatePool, mass: float, k: int = 25) -> np.ndarray:
    """Naive baseline: pool indices sorted by distance to the measured mass."""
    idx = pool.window(mass)
    order = np.argsort(np.abs(pool.masses[idx] - mass), kind="stable")
    return top_unique(pool, idx[order], k)
