"""Molecular fingerprints: Morgan radius 2, 2048 bits packed to 256 bytes per structure."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray

FP_SIZE = 2048
PACKED_SIZE = FP_SIZE // 8  # 256 bytes
MORGAN_RADIUS = 2
PROCESSED_DIR = Path("data/processed")
POOL_FPS_PATH = PROCESSED_DIR / "pool_fps.npy"
TRAIN_FPS_PATH = PROCESSED_DIR / "train_fps.npy"

_GENERATORS: dict[int, rdFingerprintGenerator.FingerprintGenerator64] = {}


def get_generator(radius: int = MORGAN_RADIUS) -> rdFingerprintGenerator.FingerprintGenerator64:
    global _GENERATORS
    if radius not in _GENERATORS:
        _GENERATORS[radius] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=FP_SIZE)
    return _GENERATORS[radius]


def compute_fingerprint(smiles: str, radius: int = MORGAN_RADIUS) -> np.ndarray:
    """Unpacked 2048-bit Morgan fingerprint as uint8 array of zeros and ones."""
    arr = np.zeros(FP_SIZE, dtype=np.uint8)
    if not smiles:
        return arr
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return arr
    gen = get_generator(radius=radius)
    fp = gen.GetFingerprint(mol)
    ConvertToNumpyArray(fp, arr)
    return arr


def compute_packed_fingerprint(smiles: str, radius: int = MORGAN_RADIUS) -> np.ndarray:
    """Packed 2048-bit Morgan fingerprint as 256 uint8 bytes."""
    return np.packbits(compute_fingerprint(smiles, radius=radius))


def unpack_fingerprints(packed: np.ndarray) -> np.ndarray:
    """Unpack (N, 256) uint8 array into (N, 2048) uint8 array of bits."""
    return np.unpackbits(packed, axis=-1)


def _process_smiles_chunk_worker(args: tuple[list[str], int]) -> np.ndarray:
    smiles_chunk, radius = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=FP_SIZE)
    buf = np.zeros(FP_SIZE, dtype=np.uint8)
    n = len(smiles_chunk)
    out = np.zeros((n, PACKED_SIZE), dtype=np.uint8)
    for i, s in enumerate(smiles_chunk):
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        fp = gen.GetFingerprint(mol)
        ConvertToNumpyArray(fp, buf)
        out[i] = np.packbits(buf)
    return out


def _process_smiles_chunk(smiles_chunk: list[str], radius: int = MORGAN_RADIUS) -> np.ndarray:
    return _process_smiles_chunk_worker((smiles_chunk, radius))


def compute_fingerprints_parallel(
    smiles_list: list[str],
    radius: int = MORGAN_RADIUS,
    n_workers: int | None = None,
    chunk_size: int = 5000,
    desc: str = "Fingerprints",
) -> np.ndarray:
    """Compute packed Morgan fingerprints for a list of SMILES in parallel."""
    n = len(smiles_list)
    if n == 0:
        return np.empty((0, PACKED_SIZE), dtype=np.uint8)

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 4) - 2)

    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    chunk_args = [(chunk, radius) for chunk in chunks]
    out = np.empty((n, PACKED_SIZE), dtype=np.uint8)

    t0 = time.time()
    processed = 0
    print(f"[{desc}] Computing {n} fingerprints (radius {radius}) across {len(chunks)} chunks with {n_workers} workers...")

    if n_workers <= 1:
        for args in chunk_args:
            chunk_out = _process_smiles_chunk_worker(args)
            out[processed : processed + len(args[0])] = chunk_out
            processed += len(args[0])
            pct = 100.0 * processed / n
            elapsed = time.time() - t0
            print(f"[{desc}] {processed}/{n} ({pct:.1f}%) in {elapsed:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_process_smiles_chunk_worker, args) for args in chunk_args]
            for fut, args in zip(futures, chunk_args):
                chunk_out = fut.result()
                out[processed : processed + len(args[0])] = chunk_out
                processed += len(args[0])
                pct = 100.0 * processed / n
                elapsed = time.time() - t0
                print(f"[{desc}] {processed}/{n} ({pct:.1f}%) in {elapsed:.1f}s")

    print(f"[{desc}] Finished {n} fingerprints in {time.time() - t0:.1f}s")
    return out


def build_pool_fingerprints(
    pool_path: Path = PROCESSED_DIR / "candidate_pool.parquet",
    out_path: Path = POOL_FPS_PATH,
    radius: int = MORGAN_RADIUS,
    n_workers: int | None = None,
) -> np.ndarray:
    """Compute and store packed fingerprints for every pool structure in row order."""
    pool = pl.read_parquet(pool_path, columns=["smiles"])
    fps = compute_fingerprints_parallel(pool["smiles"].to_list(), radius=radius, n_workers=n_workers, desc="Pool")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, fps)
    print(f"Saved {fps.shape} ({fps.nbytes / 1e6:.1f} MB) to {out_path}")
    return fps


def build_train_fingerprints(
    train_struct_path: Path = PROCESSED_DIR / "train_structures.parquet",
    out_path: Path = TRAIN_FPS_PATH,
    radius: int = MORGAN_RADIUS,
    n_workers: int | None = None,
) -> np.ndarray:
    """Compute and store packed fingerprints for every train structure in row order."""
    ts = pl.read_parquet(train_struct_path, columns=["smiles"])
    fps = compute_fingerprints_parallel(ts["smiles"].to_list(), radius=radius, n_workers=n_workers, desc="Train")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, fps)
    print(f"Saved {fps.shape} ({fps.nbytes / 1e6:.1f} MB) to {out_path}")
    return fps


def load_pool_fingerprints(path: Path = POOL_FPS_PATH) -> np.ndarray:
    """Load packed pool fingerprints."""
    return np.load(path)


def load_train_fingerprints(path: Path = TRAIN_FPS_PATH) -> np.ndarray:
    """Load packed train structure fingerprints."""
    return np.load(path)


if __name__ == "__main__":
    build_pool_fingerprints()
    build_train_fingerprints()
