"""T-029: PubChem window slicing, 20k popularity cap, and Morgan r2 2048 fingerprint caching on disk.

Safeguard:
- Tracks total cache directory size.
- Raises RuntimeError if cache size exceeds 15.0 GB.
- Memory-maps the PubChem index.
- Seed 42 for reproducibility.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray

from src import pubchem_index as pi
from src.analogs import neutral_masses
from src.match_keys import KeyCache

SEED = 42
MAX_CACHE_GB = 15.0
MAX_WINDOW_ROWS = 20000
FP_SIZE = 2048
PACKED_SIZE = FP_SIZE // 8


def check_cache_size(cache_dir: Path, max_gb: float = MAX_CACHE_GB) -> float:
    total_bytes = sum(f.stat().st_size for f in cache_dir.glob("*.npz"))
    total_gb = total_bytes / (1024**3)
    if total_gb > max_gb:
        raise RuntimeError(
            f"STOPPING: Cache size {total_gb:.2f} GB exceeded limit of {max_gb:.1f} GB!"
        )
    return total_gb


def get_dataset_molecules(queries: pl.DataFrame) -> tuple[list[str], list[str]]:
    np_queries = queries.filter(pl.col("split") == "np")
    np_mids = sorted(np_queries["molecule_id"].unique().to_list())

    ctrl_queries = queries.filter(pl.col("split") == "control")
    ctrl_all_mids = sorted(ctrl_queries["molecule_id"].unique().to_list())
    rng = np.random.default_rng(SEED)
    ctrl_500_mids = sorted(rng.choice(ctrl_all_mids, size=500, replace=False).tolist())

    return np_mids, ctrl_500_mids


def run_cache():
    print("--- T-029 PubChem Window & Fingerprint Caching ---", flush=True)
    t0 = time.time()
    processed_dir = ROOT / "data/processed"
    raw_dir = ROOT / "data/raw"
    cache_dir = processed_dir / "t029_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Opening PubChem index with memory-map...", flush=True)
    index = pi.load_index(ROOT / "data/external/pubchem_own")
    print(f"Index loaded: {len(index)} connectivity blocks.", flush=True)

    queries = pl.read_parquet(processed_dir / "validation_queries.parquet")
    meta = pl.read_parquet(
        raw_dir / "train.parquet",
        columns=["inchikey14", "adduct", "precursor_mz", "ionization_mode"],
    )
    key_cache = KeyCache(processed_dir / "match_key_cache.parquet")
    mapping = key_cache.mapping()

    precursor = meta["precursor_mz"].to_numpy().astype(np.float64)
    neutral = neutral_masses(precursor, meta["adduct"], meta["ionization_mode"])

    np_mids, ctrl_mids = get_dataset_molecules(queries)
    all_targets = [("np", mid) for mid in np_mids] + [("control", mid) for mid in ctrl_mids]

    rows_by_mol = dict(queries.group_by("molecule_id").agg(pl.col("row_idx")).iter_rows())

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
    fp_buf = np.zeros(FP_SIZE, dtype=np.uint8)

    print(f"Processing {len(all_targets)} molecules (250 NP + 500 Control)...", flush=True)

    completed = 0
    skipped = 0
    t_prev = time.time()

    for idx, (split, mid) in enumerate(all_targets):
        out_file = cache_dir / f"{mid}.npz"
        if out_file.exists():
            skipped += 1
            continue

        t_mol0 = time.time()
        q_rows = np.array(rows_by_mol[mid], dtype=np.int64)
        mol_mass = float(np.median(neutral[q_rows]))

        # 1. PubChem window +- 10 ppm
        delta = mol_mass * 10.0 * 1e-6
        lo = int(np.searchsorted(index.mass, mol_mass - delta))
        hi = int(np.searchsorted(index.mass, mol_mass + delta, side="right"))
        raw_window_size = hi - lo

        # 2. Truth presence check in raw window
        w_ik = index.ik14[lo:hi]
        mid_b = mid.encode()
        truth_key = mapping.get(mid, mid)
        truth_key_b = truth_key.encode()

        truth_indices = np.where((w_ik == mid_b) | (w_ik == truth_key_b))[0]
        raw_truth_in_window = len(truth_indices) > 0

        # 3. Popularity & mass error
        pop = index.lsid[lo:hi].astype(np.float32) + index.lpmid[lo:hi].astype(np.float32)
        mass_err = np.abs(index.mass[lo:hi] - mol_mass).astype(np.float32)

        # 4. Cap to 20,000 if needed
        if raw_window_size > MAX_WINDOW_ROWS:
            ord_pop = np.lexsort((mass_err, -pop))
            kept_sub = ord_pop[:MAX_WINDOW_ROWS]
            truth_in_kept = bool(np.any(np.isin(truth_indices, kept_sub))) if raw_truth_in_window else False
            sub_indices = lo + kept_sub
            pop_kept = pop[kept_sub]
            mass_err_kept = mass_err[kept_sub]
        else:
            truth_in_kept = raw_truth_in_window
            sub_indices = np.arange(lo, hi, dtype=np.int64)
            pop_kept = pop
            mass_err_kept = mass_err

        # 5. Compute Morgan r2 2048 fingerprints for kept rows
        n_kept = len(sub_indices)
        fps = np.zeros((n_kept, PACKED_SIZE), dtype=np.uint8)
        for i, row_id in enumerate(sub_indices):
            smi = index.smiles_at(row_id)
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fp = gen.GetFingerprint(mol)
                ConvertToNumpyArray(fp, fp_buf)
                fps[i] = np.packbits(fp_buf)

        t_window = time.time() - t_mol0

        # 6. Save to cache
        np.savez_compressed(
            out_file,
            rows=sub_indices,
            fps=fps,
            pop=pop_kept,
            mass_err=mass_err_kept,
            raw_window_size=raw_window_size,
            raw_truth_in_window=raw_truth_in_window,
            truth_in_kept=truth_in_kept,
            window_time_sec=t_window,
        )

        completed += 1
        if completed % 25 == 0 or idx == len(all_targets) - 1:
            cur_gb = check_cache_size(cache_dir, max_gb=MAX_CACHE_GB)
            elapsed = time.time() - t_prev
            rate = 25.0 / elapsed if elapsed > 0 else 0
            print(
                f"  [{completed + skipped}/{len(all_targets)}] ({rate:.1f} mol/s) "
                f"Cache size: {cur_gb:.2f} / {MAX_CACHE_GB:.1f} GB",
                flush=True,
            )
            t_prev = time.time()

    final_gb = check_cache_size(cache_dir, max_gb=MAX_CACHE_GB)
    print(
        f"Fingerprint caching complete! Processed {completed} molecules (skipped {skipped}). "
        f"Final cache size: {final_gb:.2f} GB in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    run_cache()
