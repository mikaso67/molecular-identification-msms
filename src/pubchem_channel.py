"""PubChem channel: the candidates of the +-10 ppm window of our own PubChem index, scored with the analog,
fingerprint and popularity signals (D-039), and their reciprocal rank merge with the pool ranking (T-031).

One code path for the Kaggle kernel and the parity check. No torch here: the worker processes import it.
"""

import multiprocessing
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray

from src.analogs import analog_score_details, strongest_analogs
from src.candidates import top_unique
from src.fp_model import bernoulli_log_likelihood
from src.pubchem_index import load_index
from src.rich_fp import RichFingerprinter

WINDOW_PPM = 10.0
MAX_WINDOW_ROWS = 20000
FP_BITS = 2048
WEIGHT_ANALOG = 0.3
WEIGHT_FP = 0.7
WEIGHT_POP = 0.25
WEIGHT_CONTRASTIVE = 0.7
WEIGHT_RICH = 0.5
LIST_B_CHOICES = ("analog+contrastive+pop", "contrastive+pop", "analog+ensemble+pop")
COUNT_CLIP = 255
RRF_K = 3
MERGE_DEPTH = 60
KEY_BLOCK = 50
CHUNK_ROWS = 500
SCORE_CHUNK = 4096

_WORKER = {}


def window_rows(index, mass: float, ppm: float = WINDOW_PPM, cap: int = MAX_WINDOW_ROWS):
    """Rows of the index within +-ppm of a neutral mass, with popularity and absolute mass error.

    A window above `cap` rows keeps the `cap` most popular rows (smaller mass error on ties).
    Returns rows (int64), pop (float32, lsid + lpmid), mass_error (float32), size of the raw window."""
    delta = mass * ppm * 1e-6
    lo = int(np.searchsorted(index.mass, mass - delta))
    hi = int(np.searchsorted(index.mass, mass + delta, side="right"))
    pop = index.lsid[lo:hi].astype(np.float32) + index.lpmid[lo:hi].astype(np.float32)
    mass_error = np.abs(index.mass[lo:hi] - mass).astype(np.float32)
    if hi - lo <= cap:
        return np.arange(lo, hi, dtype=np.int64), pop, mass_error, hi - lo
    kept = np.lexsort((mass_error, -pop))[:cap]
    return lo + kept, pop[kept], mass_error[kept], hi - lo


def morgan_packed(index, generator, rows) -> np.ndarray:
    """Packed Morgan radius 2, 2048 bit fingerprints of the given rows, zeros for an unparsable SMILES."""
    packed = np.zeros((len(rows), FP_BITS // 8), dtype=np.uint8)
    bits = np.zeros(FP_BITS, dtype=np.uint8)
    for position, row in enumerate(rows):
        molecule = Chem.MolFromSmiles(index.smiles_at(int(row)))
        if molecule is not None:
            ConvertToNumpyArray(generator.GetFingerprint(molecule), bits)
            packed[position] = np.packbits(bits)
    return packed


def morgan_counts(index, generator, rows) -> np.ndarray:
    """Morgan radius 2, 2048 count fingerprints of the given rows (uint8, clipped at 255), zeros for an unparsable SMILES."""
    counts = np.zeros((len(rows), FP_BITS), dtype=np.uint8)
    for position, row in enumerate(rows):
        molecule = Chem.MolFromSmiles(index.smiles_at(int(row)))
        if molecule is not None:
            counts[position] = np.minimum(generator.GetCountFingerprintAsNumPy(molecule), COUNT_CLIP)
    return counts


def _start_worker(folder: str, rich_bits: np.ndarray | None = None) -> None:
    RDLogger.DisableLog("rdApp.*")
    _WORKER["index"] = load_index(folder)
    _WORKER["generator"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    _WORKER["rich"] = RichFingerprinter(rich_bits) if rich_bits is not None else None


def _worker_fingerprints(rows) -> np.ndarray:
    return morgan_packed(_WORKER["index"], _WORKER["generator"], rows)


def _worker_counts(rows) -> np.ndarray:
    return morgan_counts(_WORKER["index"], _WORKER["generator"], rows)


def _worker_rich(rows) -> np.ndarray:
    return _WORKER["rich"].packed([_WORKER["index"].smiles_at(int(row)) for row in rows])


class FingerprintPool:
    """Morgan fingerprints of index rows in worker processes (workers=0: in this process), and the rich fingerprints
    when the kept bit indices are given.

    The workers are spawned, so they do not inherit the numba threads or the data of the caller."""

    def __init__(self, folder, workers: int, rich_bits: np.ndarray | None = None):
        self.folder = str(folder)
        self.pool = None
        if workers:
            self.pool = multiprocessing.get_context("spawn").Pool(workers, _start_worker, (self.folder, rich_bits))
        else:
            _start_worker(self.folder, rich_bits)

    def _run(self, function, rows: np.ndarray) -> np.ndarray:
        if self.pool is None:
            return function(rows)
        chunks = np.array_split(rows, max(1, len(rows) // CHUNK_ROWS))
        return np.concatenate(self.pool.map(function, chunks))

    def fingerprints(self, rows: np.ndarray) -> np.ndarray:
        return self._run(_worker_fingerprints, rows)

    def counts(self, rows: np.ndarray) -> np.ndarray:
        return self._run(_worker_counts, rows)

    def rich(self, rows: np.ndarray) -> np.ndarray:
        """Packed rich fingerprints (kept bits) of the given rows."""
        return self._run(_worker_rich, rows)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


def z_score(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.zeros(len(values), dtype=np.float32)
    spread = float(np.std(values))
    if spread < 1e-8:
        return np.zeros(len(values), dtype=np.float32)
    return ((values - np.mean(values)) / spread).astype(np.float32)


def known_analogs(ref_rows: np.ndarray, sims: np.ndarray, structure_of_row: np.ndarray):
    """Train structures behind the kept analog spectra of a molecule and their best similarity."""
    structures, values = strongest_analogs(ref_rows.ravel(), sims.ravel(), structure_of_row)
    known = structures >= 0
    return structures[known], values[known]


def channel_scores(
    packed: np.ndarray, pop: np.ndarray, fp_probs: np.ndarray, analog_fps: np.ndarray, analog_sims: np.ndarray,
) -> np.ndarray:
    """0.3 z(analog) + 0.7 z(fp) + 0.25 pop, the z scores taken over the window of the molecule."""
    analog = np.zeros(len(packed), dtype=np.float32)
    fp = np.zeros(len(packed), dtype=np.float32)
    for start in range(0, len(packed), SCORE_CHUNK):
        part = slice(start, start + SCORE_CHUNK)
        if len(analog_fps):
            analog[part] = analog_score_details(packed[part], analog_fps, analog_sims)[:, 0]
        fp[part] = bernoulli_log_likelihood(fp_probs, np.unpackbits(packed[part], axis=1).astype(np.float32))
    return WEIGHT_ANALOG * z_score(analog) + WEIGHT_FP * z_score(fp) + WEIGHT_POP * pop


def ranked_window(
    index, fingerprints: FingerprintPool, mass: float, fp_probs: np.ndarray, train_fps: np.ndarray,
    analog_structures: np.ndarray, analog_sims: np.ndarray,
) -> np.ndarray:
    """Rows of the capped window in channel score order (smaller mass error on ties)."""
    rows, pop, mass_error, _ = window_rows(index, mass)
    if len(rows) == 0:
        return rows
    scores = channel_scores(fingerprints.fingerprints(rows), pop, fp_probs, train_fps[analog_structures], analog_sims)
    return rows[np.lexsort((mass_error, -scores))]


def contrastive_channel_scores(
    counts: np.ndarray, pop: np.ndarray, contrastive: np.ndarray, analog_fps: np.ndarray, analog_sims: np.ndarray,
    list_b: str = LIST_B_CHOICES[0], rich: np.ndarray | None = None,
) -> np.ndarray:
    """List B score with the contrastive model in place of the fingerprint likelihood, the z scores taken over the window:
    "analog+contrastive+pop" = 0.3 z(analog) + 0.7 z(contrastive) + 0.25 pop, "contrastive+pop" = z(contrastive) + 0.25 pop,
    "analog+ensemble+pop" = 0.3 z(analog) + 0.7 z(z(contrastive) + 0.5 z(rich)) + 0.25 pop (rich: rich fingerprint likelihood)."""
    if list_b not in LIST_B_CHOICES:
        raise ValueError(f"list_b must be one of {LIST_B_CHOICES}, not {list_b!r}")
    if list_b == "contrastive+pop":
        return z_score(contrastive) + WEIGHT_POP * pop
    if list_b == "analog+ensemble+pop":
        if rich is None:
            raise ValueError("the ensemble list B needs the rich fingerprint scores")
        contrastive = z_score(contrastive) + WEIGHT_RICH * z_score(rich)
    analog = np.zeros(len(counts), dtype=np.float32)
    if len(analog_fps):
        for start in range(0, len(counts), SCORE_CHUNK):
            part = slice(start, start + SCORE_CHUNK)
            analog[part] = analog_score_details(np.packbits(counts[part] > 0, axis=1), analog_fps, analog_sims)[:, 0]
    return WEIGHT_ANALOG * z_score(analog) + WEIGHT_CONTRASTIVE * z_score(contrastive) + WEIGHT_POP * pop


def ranked_window_contrastive(
    index, fingerprints: FingerprintPool, mass: float, score_counts, train_fps: np.ndarray,
    analog_structures: np.ndarray, analog_sims: np.ndarray, list_b: str = LIST_B_CHOICES[0], score_rich=None,
) -> np.ndarray:
    """Rows of the capped window in list B order (smaller mass error on ties). score_counts maps the (n, 2048)
    count fingerprints of the window to the contrastive scores of the molecule; score_rich maps the packed rich
    fingerprints of the window to the rich likelihood of the molecule (ensemble list B only)."""
    rows, pop, mass_error, _ = window_rows(index, mass)
    if len(rows) == 0:
        return rows
    counts = fingerprints.counts(rows)
    rich = score_rich(fingerprints.rich(rows)) if list_b == "analog+ensemble+pop" and score_rich is not None else None
    scores = contrastive_channel_scores(
        counts, pop, score_counts(counts), train_fps[analog_structures], analog_sims, list_b, rich,
    )
    return rows[np.lexsort((mass_error, -scores))]


def first_unique_rows(index, key_cache, rows: np.ndarray, depth: int) -> tuple[list[str], list[str]]:
    """Matching keys and SMILES of the first `depth` distinct keys down `rows`. Keys are computed one block at a time."""
    seen, keys, smiles = set(), [], []
    for start in range(0, len(rows), KEY_BLOCK):
        block = rows[start : start + KEY_BLOCK]
        texts = [index.smiles_at(int(row)) for row in block]
        for key, text in zip(key_cache.get_many(index.ik14[block].astype("U14").tolist(), texts), texts):
            if key not in seen:
                seen.add(key)
                keys.append(key)
                smiles.append(text)
                if len(keys) == depth:
                    return keys, smiles
    return keys, smiles


def merge_ranked(first: list, second: list, weight: float, size: int, k: int = RRF_K, skip=()) -> list:
    """Reciprocal rank merge of two lists of (key, smiles): 1 / (k + rank_first) + weight / (k + rank_second).
    A key in both lists adds up and keeps the smiles of the first list. Ties keep the first list's order.
    The keys in `skip` are left out of the second list but keep their rank there."""
    scores, smiles = defaultdict(float), {}
    for rank, (key, text) in enumerate(first, start=1):
        scores[key] += 1.0 / (k + rank)
        smiles[key] = text
    for rank, (key, text) in enumerate(second, start=1):
        if key not in skip:
            scores[key] += weight / (k + rank)
            smiles.setdefault(key, text)
    order = sorted(scores, key=lambda key: -scores[key])
    return [(key, smiles[key]) for key in order[:size]]


def pool_entries(pool, ordered: np.ndarray, n_tier: int, depth: int = MERGE_DEPTH) -> tuple[list, int]:
    """First `depth` distinct keys of the pool ranking as (key, smiles), and how many of them are the library tier."""
    chosen = top_unique(pool, ordered, depth)
    keys = pool.keys_of(chosen).tolist()
    tier_keys = set(pool.keys_of(ordered[:n_tier]).tolist()) if n_tier else set()
    return list(zip(keys, pool.smiles[chosen].tolist())), sum(key in tier_keys for key in keys)


def merge_with_tier(pool_list: list, tier: int, pubchem_list: list, weight: float, size: int = 25) -> list:
    """The tier stays on top unchanged; below it, the merge of the pool list (ranks from 1 below the tier) and
    the PubChem list (full ranks, the tier keys left out)."""
    if tier >= size:
        return pool_list[:size]
    tier_keys = {key for key, _ in pool_list[:tier]}
    return pool_list[:tier] + merge_ranked(pool_list[tier:], pubchem_list, weight, size - tier, skip=tier_keys)
