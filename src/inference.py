"""Inference on unseen molecules: masses, candidate fallbacks and submission checks."""

import numpy as np
import polars as pl
from rdkit import Chem

from src.candidates import PPM_WINDOW, CandidatePool, top_unique
from src.chem import neutral_mass
from src.library_search import HYBRID_THRESHOLD, LibrarySearch, library_analog_order
from src.spectra import ENTROPY

WIDER_PPM = 30.0
DEFAULT_ADDUCT = {"positive": "[M+H]+", "negative": "[M-H]-"}


def query_molecule_masses(spectra: pl.DataFrame) -> pl.DataFrame:
    """Median neutral mass per molecule; a spectrum with an unknown adduct uses the default adduct of its mode."""
    masses = []
    for mz, adduct, mode in spectra.select("precursor_mz", "adduct", "ionization_mode").iter_rows():
        mass = neutral_mass(mz, adduct)
        masses.append(mass if mass is not None else neutral_mass(mz, DEFAULT_ADDUCT.get(mode, "[M+H]+")))
    return (
        spectra.select("molecule_id").with_columns(pl.Series("mass", masses, dtype=pl.Float64))
        .group_by("molecule_id", maintain_order=True).agg(pl.col("mass").median())
    )


def nearest_by_mass(pool: CandidatePool, mass: float, k: int = 25) -> np.ndarray:
    """The k structures closest in mass, one per matching key, however far they are."""
    position = int(np.searchsorted(pool.masses, mass))
    for width in (4 * k, 40 * k, len(pool)):
        idx = np.arange(max(0, position - width), min(len(pool), position + width))
        order = np.argsort(np.abs(pool.masses[idx] - mass), kind="stable")
        top = top_unique(pool, idx[order], k)
        if len(top) == k or width >= len(pool):
            return top
    return top


def rank_molecule(
    search: LibrarySearch, mass: float, query_rows: np.ndarray, allowed: np.ndarray,
    threshold: float = HYBRID_THRESHOLD, k: int = 25,
) -> np.ndarray:
    """Hybrid ranking in 10 ppm; if nothing is there, the same in 30 ppm; else the nearest masses."""
    for ppm in (PPM_WINDOW, WIDER_PPM):
        window = search.pool.window(mass, ppm)
        if len(window):
            scores = search.candidate_scores(window, query_rows, allowed, ENTROPY)
            return search.rank_hybrid(mass, window, scores, threshold, k)
    return nearest_by_mass(search.pool, mass, k)


def fill_short_list(pool: CandidatePool, mass: float, ranked: np.ndarray, k: int = 25) -> np.ndarray:
    """Complete a list shorter than k with the 30 ppm window by mass error, then the nearest masses.
    What is already ranked keeps its place."""
    if len(ranked) >= k:
        return ranked
    window = pool.window(mass, WIDER_PPM)
    nearest = window[np.argsort(np.abs(pool.masses[window] - mass), kind="stable")]
    filled = top_unique(pool, np.concatenate([ranked, nearest]).astype(np.int64), k)
    if len(filled) < k:
        filled = top_unique(pool, np.concatenate([filled, nearest_by_mass(pool, mass, k)]).astype(np.int64), k)
    return filled


def rank_with_analogs(
    pool: CandidatePool, mass: float, window: np.ndarray, library_scores: np.ndarray, analog_scores: np.ndarray,
    threshold: float = HYBRID_THRESHOLD, k: int = 25,
) -> np.ndarray:
    """Library matches first, then the analog score, then the mass error; short lists are filled."""
    order = library_analog_order(library_scores, analog_scores, pool.masses[window] - mass, pool.keys[window], threshold)
    return fill_short_list(pool, mass, top_unique(pool, window[order], k), k)


def submission_problems(submission: pl.DataFrame, sample: pl.DataFrame, k: int = 25) -> list[str]:
    """Everything wrong with a submission: ids and order, list lengths, unparsable SMILES."""
    if submission.columns != sample.columns:
        return [f"columns {submission.columns} instead of {sample.columns}"]
    if submission["molecule_id"].to_list() != sample["molecule_id"].to_list():
        return ["molecule_id column differs from the sample submission (ids or order)"]
    problems = []
    for mid, cell in submission.iter_rows():
        smiles = [s for s in (cell or "").split(";") if s]
        if not smiles or len(smiles) > k:
            problems.append(f"{mid}: {len(smiles)} SMILES")
        bad = sum(Chem.MolFromSmiles(s) is None for s in smiles)
        if bad:
            problems.append(f"{mid}: {bad} unparsable SMILES")
    return problems
