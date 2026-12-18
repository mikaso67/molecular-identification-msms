"""Cache builder, 5% pilot benchmark, mixed-precision GPU trainer, and full val evaluator for T-100."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import queue
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import torch
import torch.nn.functional as F

from src.rr_data import (
    H_MASS,
    H_SHIFTS,
    MAX_FRAG_MASSES,
    MAX_PEAKS,
    PROTON,
    TOP_K,
    clamp_workers,
)
from src.rr_model import (
    COUNT_CLIP,
    FP_DIM,
    MORGAN_RADIUS,
    RerankerModel,
    benchmark_cpu_25_candidates,
    compute_mrr_metrics,
    default_model_config,
    freeze_rerank_order,
    load_model_bundle,
    load_prior_bundle,
    save_model_bundle,
    z_scores_1d,
)

RDLogger.DisableLog("rdApp.*")

SEED = 42
RR_DATA_DIR = ROOT / "data/processed/rr_data"
CACHE_DIR = ROOT / "data/processed/rr_model_cache"
MODEL_OUT_DIR = ROOT / "data/processed/rr_model"
MAX_CANDS_PER_LIST = 50
ALPHAS = (0.25, 0.5, 1.0, 2.0)

_FP_WORKER_GEN = None


def set_all_seeds(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch CPU/CUDA seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fp_worker_init() -> None:
    global _FP_WORKER_GEN
    RDLogger.DisableLog("rdApp.*")
    _FP_WORKER_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=FP_DIM)


def _fp_worker_batch(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gen = _FP_WORKER_GEN
    lengths = np.empty(len(smiles_list), dtype=np.int32)
    idx_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            lengths[i] = 0
            continue
        arr = np.minimum(gen.GetCountFingerprintAsNumPy(mol), COUNT_CLIP)
        nz = np.flatnonzero(arr)
        lengths[i] = len(nz)
        if len(nz) > 0:
            idx_parts.append(nz.astype(np.uint16))
            cnt_parts.append(arr[nz].astype(np.uint8))
    idx_all = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.uint16)
    cnt_all = np.concatenate(cnt_parts) if cnt_parts else np.empty(0, dtype=np.uint8)
    return lengths, idx_all, cnt_all


def build_candidate_cache(frag_dir: Path, out_dir: Path, workers: int = 4) -> None:
    """Build memmapped neutral fragment and sparse Morgan count FP store from fragments_cache."""
    meta_path = out_dir / "cand_meta.json"
    if meta_path.exists():
        return
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted(frag_dir.glob("part_*.parquet"))
    n_workers = clamp_workers(workers)

    t0 = time.time()
    print(f"[cache] Building candidate store from {len(parts)} fragment files (workers={n_workers})...", flush=True)
    frag_ptr_parts = [np.zeros(1, dtype=np.int64)]
    fp_ptr_parts = [np.zeros(1, dtype=np.int64)]
    iks_parts: list[np.ndarray] = []
    frag_offset = 0
    fp_offset = 0

    with (
        open(cand_dir / "frag_masses.bin", "wb") as f_frag,
        open(cand_dir / "fp_idx.bin", "wb") as f_idx,
        open(cand_dir / "fp_cnt.bin", "wb") as f_cnt,
        ProcessPoolExecutor(max_workers=n_workers, initializer=_fp_worker_init) as pool,
    ):
        for p_idx, p_file in enumerate(parts):
            df = pl.read_parquet(p_file, columns=["inchikey14", "smiles", "neutral_masses"])
            iks = df["inchikey14"].to_numpy().astype("S14")
            iks_parts.append(iks)

            masses_list = df["neutral_masses"].to_list()
            m_lens = np.array([len(m) for m in masses_list], dtype=np.int64)
            m_ptr = frag_offset + np.cumsum(m_lens)
            frag_ptr_parts.append(m_ptr)
            frag_offset = int(m_ptr[-1])
            flat_m = np.concatenate([np.asarray(m, dtype=np.float32) for m in masses_list if len(m) > 0])
            flat_m.astype("<f4", copy=False).tofile(f_frag)

            smiles = df["smiles"].to_list()
            sub_size = max(500, len(smiles) // max(1, n_workers * 4))
            sub_batches = [smiles[i : i + sub_size] for i in range(0, len(smiles), sub_size)]
            res_list = list(pool.map(_fp_worker_batch, sub_batches))
            fp_lens = np.concatenate([r[0] for r in res_list]).astype(np.int64)
            fp_ptr = fp_offset + np.cumsum(fp_lens)
            fp_ptr_parts.append(fp_ptr)
            fp_offset = int(fp_ptr[-1])
            for _, r_idx, r_cnt in res_list:
                if len(r_idx) > 0:
                    r_idx.astype("<u2", copy=False).tofile(f_idx)
                    r_cnt.astype("u1", copy=False).tofile(f_cnt)

            if (p_idx + 1) % 10 == 0 or (p_idx + 1) == len(parts):
                print(f"  [cand_cache] {p_idx + 1}/{len(parts)} parts in {time.time() - t0:.1f}s", flush=True)

    all_iks = np.concatenate(iks_parts)
    order = np.argsort(all_iks, kind="mergesort")
    np.save(cand_dir / "sorted_iks.npy", all_iks[order])
    np.save(cand_dir / "sorted_ids.npy", order.astype(np.int32))
    np.save(cand_dir / "frag_ptr.npy", np.concatenate(frag_ptr_parts))
    np.save(cand_dir / "fp_ptr.npy", np.concatenate(fp_ptr_parts))
    meta = {
        "n_candidates": int(len(all_iks)),
        "total_neutral_frags": int(frag_offset),
        "total_fp_nnz": int(fp_offset),
        "build_seconds": round(time.time() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache] Candidate store ready: {meta}", flush=True)


def _lookup_cand_ids(sorted_iks: np.ndarray, sorted_ids: np.ndarray, query_iks: list[str]) -> np.ndarray:
    q = np.asarray(query_iks, dtype="S14")
    pos = np.searchsorted(sorted_iks, q)
    pos_clip = np.minimum(pos, len(sorted_iks) - 1)
    if not np.all(sorted_iks[pos_clip] == q):
        raise KeyError("Missing candidate InChIKey14 in candidate store")
    return sorted_ids[pos_clip]


def _flatten_float32_lists(col: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    arr_list = col.to_list()
    lens = np.array([len(x) for x in arr_list], dtype=np.int64)
    flat = np.concatenate([np.asarray(x, dtype=np.float32) for x in arr_list if len(x) > 0])
    return lens, flat


def build_split_cache(split_name: str, split_dir: Path, cache_dir: Path) -> None:
    """Convert rr_data train/ or val/ parquet shards into flat memmapped binary arrays."""
    out_dir = cache_dir / split_name
    meta_path = out_dir / "split_meta.json"
    if meta_path.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = cache_dir / "candidates"
    sorted_iks = np.load(cand_dir / "sorted_iks.npy")
    sorted_ids = np.load(cand_dir / "sorted_ids.npy")

    parts = sorted(split_dir.glob("part_*.parquet"))
    t0 = time.time()
    print(f"[cache] Building {split_name} store from {len(parts)} parquet parts...", flush=True)

    pol_parts: list[np.ndarray] = []
    n_peaks_parts: list[np.ndarray] = []
    peak_ptr_parts = [np.zeros(1, dtype=np.int64)]
    truth_idx_parts: list[np.ndarray] = []
    n_cands_parts: list[np.ndarray] = []
    cand_ptr_parts = [np.zeros(1, dtype=np.int64)]
    truth_cand_id_parts: list[np.ndarray] = []
    has_val_neg_parts: list[np.ndarray] = []
    peak_offset = 0
    cand_offset = 0

    cols = [
        "polarity",
        "peak_mz",
        "peak_intensity",
        "truth_index",
        "n_candidates",
        "candidate_inchikey14",
    ]
    if split_name == "val":
        cols.extend(["has_val_neg_in_train", "candidate_in_train_split"])

    f_cits = open(out_dir / "cand_in_train_split.bin", "wb") if split_name == "val" else None
    try:
        with (
            open(out_dir / "peak_mz.bin", "wb") as f_pmz,
            open(out_dir / "peak_int.bin", "wb") as f_pint,
            open(out_dir / "cand_ids.bin", "wb") as f_cids,
        ):
            for p_idx, p_file in enumerate(parts):
                df = pl.read_parquet(p_file, columns=cols)
                pol = np.where(df["polarity"].to_numpy() == "positive", 1, -1).astype(np.int8)
                pol_parts.append(pol)

                mz_lens, mz_flat = _flatten_float32_lists(df["peak_mz"])
                int_lens, int_flat = _flatten_float32_lists(df["peak_intensity"])
                assert np.array_equal(mz_lens, int_lens)
                n_peaks_parts.append(mz_lens.astype(np.uint8))
                p_ptr = peak_offset + np.cumsum(mz_lens)
                peak_ptr_parts.append(p_ptr)
                peak_offset = int(p_ptr[-1])
                mz_flat.astype("<f4", copy=False).tofile(f_pmz)
                int_flat.astype("<f4", copy=False).tofile(f_pint)

                tidx = df["truth_index"].to_numpy().astype(np.int16)
                nc = df["n_candidates"].to_numpy().astype(np.int16)
                truth_idx_parts.append(tidx)
                n_cands_parts.append(nc)

                c_ptr = cand_offset + np.cumsum(nc.astype(np.int64))
                cand_ptr_parts.append(c_ptr)
                cand_offset = int(c_ptr[-1])

                flat_ciks = df["candidate_inchikey14"].explode().to_list()
                cids = _lookup_cand_ids(sorted_iks, sorted_ids, flat_ciks)
                cids.astype("<i4", copy=False).tofile(f_cids)

                local_starts = np.concatenate([[0], np.cumsum(nc[:-1].astype(np.int64))])
                truth_cand_id_parts.append(cids[local_starts + tidx.astype(np.int64)])

                if split_name == "val":
                    has_val_neg_parts.append(df["has_val_neg_in_train"].to_numpy().astype(bool))
                    flat_cits = np.asarray(df["candidate_in_train_split"].explode().to_list(), dtype=bool)
                    flat_cits.tofile(f_cits)

                if (p_idx + 1) % 7 == 0 or (p_idx + 1) == len(parts):
                    print(f"  [{split_name}_cache] {p_idx + 1}/{len(parts)} parts in {time.time() - t0:.1f}s", flush=True)
    finally:
        if f_cits is not None:
            f_cits.close()

    np.save(out_dir / "polarity_sign.npy", np.concatenate(pol_parts))
    np.save(out_dir / "n_peaks.npy", np.concatenate(n_peaks_parts))
    np.save(out_dir / "peak_ptr.npy", np.concatenate(peak_ptr_parts))
    np.save(out_dir / "truth_index.npy", np.concatenate(truth_idx_parts))
    np.save(out_dir / "n_candidates.npy", np.concatenate(n_cands_parts))
    np.save(out_dir / "cand_ptr.npy", np.concatenate(cand_ptr_parts))

    truth_cids = np.concatenate(truth_cand_id_parts)
    if split_name == "train":
        order = np.argsort(truth_cids, kind="mergesort")
        sorted_truth = truth_cids[order]
        breaks = np.flatnonzero(sorted_truth[1:] != sorted_truth[:-1]) + 1
        struct_ptr = np.concatenate([[0], breaks, [len(sorted_truth)]]).astype(np.int64)
        np.save(out_dir / "struct_ptr.npy", struct_ptr)
        np.save(out_dir / "struct_spec_ids.npy", order.astype(np.int32))
        n_structs = len(struct_ptr) - 1
    else:
        np.save(out_dir / "has_val_neg_in_train.npy", np.concatenate(has_val_neg_parts))
        n_structs = int(len(np.unique(truth_cids)))

    meta = {
        "n_spectra": int(len(truth_cids)),
        "n_unique_truth": int(n_structs),
        "total_peaks": int(peak_offset),
        "total_candidates": int(cand_offset),
        "build_seconds": round(time.time() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache] {split_name} store ready: {meta}", flush=True)


@njit(cache=True, nogil=True)
def _ionic_and_match_one(
    neutral: np.ndarray,
    polarity_sign: int,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    n_peaks: int,
    out_w: np.ndarray,
    out_ions: np.ndarray,
) -> tuple[int, float]:
    n_neu = len(neutral)
    if n_neu == 0:
        return 0, 0.0
    shifts = float(polarity_sign) * PROTON + H_SHIFTS * H_MASS
    idx = np.zeros(5, dtype=np.int64)
    for k in range(5):
        s = shifts[k]
        p = 0
        while p < n_neu and neutral[p] + s <= 0.0:
            p += 1
        idx[k] = p
    n_ions = 0
    last_round = -1e18
    while n_ions < MAX_FRAG_MASSES:
        best_k = -1
        best_val = 1e18
        for k in range(5):
            p = idx[k]
            if p < n_neu:
                val = neutral[p] + shifts[k]
                if val < best_val:
                    best_val = val
                    best_k = k
        if best_k == -1:
            break
        idx[best_k] += 1
        r = np.round(best_val, 5)
        if n_ions == 0 or r != last_round:
            out_ions[n_ions] = best_val
            n_ions += 1
            last_round = r
    if n_ions == 0 or n_peaks == 0:
        return n_ions, 0.0
    j = 0
    base_score = 0.0
    for p in range(n_peaks):
        mz = peak_mz[p]
        while j < n_ions and out_ions[j] < mz:
            j += 1
        d = 1e9
        if j < n_ions:
            diff_hi = abs(out_ions[j] - mz)
            if diff_hi < d:
                d = diff_hi
        if j > 0:
            diff_lo = abs(mz - out_ions[j - 1])
            if diff_lo < d:
                d = diff_lo
        if d < 0.02:
            out_w[p, 2] = 1
            if d < 0.01:
                out_w[p, 1] = 1
            if d < 0.005:
                out_w[p, 0] = 1
        if d <= 0.01:
            base_score += peak_int[p]
    return n_ions, base_score


@njit(cache=True, nogil=True, parallel=True)
def _compute_val_baseline_numba(
    polarity_sign: np.ndarray,
    n_peaks_arr: np.ndarray,
    peak_ptr: np.ndarray,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    cand_ptr: np.ndarray,
    cand_ids: np.ndarray,
    frag_ptr: np.ndarray,
    frag_masses: np.ndarray,
    out_scores: np.ndarray,
) -> None:
    n_spec = len(polarity_sign)
    for s in prange(n_spec):
        pol = int(polarity_sign[s])
        npk = int(n_peaks_arr[s])
        plo = peak_ptr[s]
        pmz = peak_mz[plo : plo + npk]
        pint = peak_int[plo : plo + npk]
        clo = cand_ptr[s]
        chi = cand_ptr[s + 1]
        ions_buf = np.empty(MAX_FRAG_MASSES, dtype=np.float32)
        dummy_w = np.empty((MAX_PEAKS, 3), dtype=np.uint8)
        for pos in range(clo, chi):
            cid = cand_ids[pos]
            flo = frag_ptr[cid]
            fhi = frag_ptr[cid + 1]
            _, bs = _ionic_and_match_one(frag_masses[flo:fhi], pol, pmz, pint, npk, dummy_w, ions_buf)
            out_scores[pos] = bs


@njit(cache=True, nogil=True, parallel=True)
def _prepare_batch_numba(
    spec_indices: np.ndarray,
    peak_indices: np.ndarray,
    polarity_sign: np.ndarray,
    n_peaks_arr: np.ndarray,
    peak_ptr: np.ndarray,
    peak_mz_store: np.ndarray,
    peak_int_store: np.ndarray,
    cand_ptr: np.ndarray,
    cand_ids_store: np.ndarray,
    frag_ptr: np.ndarray,
    frag_masses: np.ndarray,
    fp_ptr: np.ndarray,
    fp_idx: np.ndarray,
    fp_cnt: np.ndarray,
    out_pmz: np.ndarray,
    out_pint: np.ndarray,
    out_pmask: np.ndarray,
    out_cmask: np.ndarray,
    out_fp: np.ndarray,
    out_base: np.ndarray,
    out_ind: np.ndarray,
    out_n_frags: np.ndarray,
) -> None:
    bsz = len(spec_indices)
    max_cands = out_cmask.shape[1]
    for b in prange(bsz):
        s = spec_indices[b]
        ps = peak_indices[b]
        npk = int(n_peaks_arr[ps])
        if npk > MAX_PEAKS:
            npk = MAX_PEAKS
        plo = peak_ptr[ps]
        for p in range(npk):
            out_pmz[b, p] = peak_mz_store[plo + p]
            out_pint[b, p] = peak_int_store[plo + p]
            out_pmask[b, p] = True

        pol = int(polarity_sign[s])
        shift = float(pol) * PROTON
        clo = cand_ptr[s]
        chi = cand_ptr[s + 1]
        nc = chi - clo
        if nc > max_cands:
            nc = max_cands
        pmz_slice = out_pmz[b, :npk]
        pint_slice = out_pint[b, :npk]
        ions_buf = np.empty(MAX_FRAG_MASSES, dtype=np.float32)

        for c in range(nc):
            flat_idx = b * max_cands + c
            cid = cand_ids_store[clo + c]
            out_cmask[b, c] = True

            plo_fp = fp_ptr[cid]
            phi_fp = fp_ptr[cid + 1]
            for k in range(plo_fp, phi_fp):
                out_fp[flat_idx, fp_idx[k]] = fp_cnt[k]

            flo = frag_ptr[cid]
            fhi = frag_ptr[cid + 1]
            cnt_pos = 0
            for j in range(flo, fhi):
                if frag_masses[j] + shift > 0.0:
                    cnt_pos += 1
            out_n_frags[flat_idx] = cnt_pos

            _, bs = _ionic_and_match_one(
                frag_masses[flo:fhi],
                pol,
                pmz_slice,
                pint_slice,
                npk,
                out_ind[b, c],
                ions_buf,
            )
            out_base[b, c] = bs


@njit(cache=True, nogil=True, parallel=True)
def _pack_frags_numba(
    spec_indices: np.ndarray,
    cand_ptr: np.ndarray,
    cand_ids_store: np.ndarray,
    polarity_sign: np.ndarray,
    max_cands: int,
    frag_ptr: np.ndarray,
    frag_masses: np.ndarray,
    frag_offsets: np.ndarray,
    out_flat_mz: np.ndarray,
    out_cand_idx: np.ndarray,
) -> None:
    bsz = len(spec_indices)
    for b in prange(bsz):
        s = spec_indices[b]
        shift = float(polarity_sign[s]) * PROTON
        clo = cand_ptr[s]
        chi = cand_ptr[s + 1]
        nc = chi - clo
        if nc > max_cands:
            nc = max_cands
        for c in range(nc):
            flat_idx = b * max_cands + c
            cid = cand_ids_store[clo + c]
            flo = frag_ptr[cid]
            fhi = frag_ptr[cid + 1]
            off = frag_offsets[flat_idx]
            pos = 0
            for j in range(flo, fhi):
                val = frag_masses[j] + shift
                if val > 0.0:
                    out_flat_mz[off + pos] = val
                    out_cand_idx[off + pos] = flat_idx
                    pos += 1


class MemmapSplit:
    """Read-only handle to candidate store and one split store (train or val)."""

    def __init__(self, cache_dir: Path, split_name: str):
        cand_dir = cache_dir / "candidates"
        cand_meta = json.loads((cache_dir / "cand_meta.json").read_text(encoding="utf-8"))
        self.frag_ptr = np.load(cand_dir / "frag_ptr.npy")
        self.frag_masses = np.memmap(
            cand_dir / "frag_masses.bin", mode="r", dtype="<f4", shape=(cand_meta["total_neutral_frags"],)
        )
        self.fp_ptr = np.load(cand_dir / "fp_ptr.npy")
        self.fp_idx = np.memmap(cand_dir / "fp_idx.bin", mode="r", dtype="<u2", shape=(cand_meta["total_fp_nnz"],))
        self.fp_cnt = np.memmap(cand_dir / "fp_cnt.bin", mode="r", dtype="u1", shape=(cand_meta["total_fp_nnz"],))

        s_dir = cache_dir / split_name
        s_meta = json.loads((s_dir / "split_meta.json").read_text(encoding="utf-8"))
        self.split_name = split_name
        self.n_spectra = s_meta["n_spectra"]
        self.polarity_sign = np.load(s_dir / "polarity_sign.npy")
        self.n_peaks = np.load(s_dir / "n_peaks.npy")
        self.peak_ptr = np.load(s_dir / "peak_ptr.npy")
        self.peak_mz = np.memmap(s_dir / "peak_mz.bin", mode="r", dtype="<f4", shape=(s_meta["total_peaks"],))
        self.peak_int = np.memmap(s_dir / "peak_int.bin", mode="r", dtype="<f4", shape=(s_meta["total_peaks"],))
        self.truth_index = np.load(s_dir / "truth_index.npy")
        self.n_candidates = np.load(s_dir / "n_candidates.npy")
        self.cand_ptr = np.load(s_dir / "cand_ptr.npy")
        self.cand_ids = np.memmap(s_dir / "cand_ids.bin", mode="r", dtype="<i4", shape=(s_meta["total_candidates"],))

        if split_name == "train":
            self.struct_ptr = np.load(s_dir / "struct_ptr.npy")
            self.struct_spec_ids = np.load(s_dir / "struct_spec_ids.npy")
            self.n_structs = len(self.struct_ptr) - 1
        else:
            self.has_val_neg_in_train = np.load(s_dir / "has_val_neg_in_train.npy")
            self.cand_in_train_split = np.memmap(
                s_dir / "cand_in_train_split.bin", mode="r", dtype=bool, shape=(s_meta["total_candidates"],)
            )
            base_path = s_dir / "val_baseline_scores.bin"
            if not base_path.exists():
                t0 = time.time()
                print("[cache] Computing exact val baseline scores...", flush=True)
                scores = np.empty(s_meta["total_candidates"], dtype="<f4")
                _compute_val_baseline_numba(
                    self.polarity_sign,
                    self.n_peaks,
                    self.peak_ptr,
                    self.peak_mz,
                    self.peak_int,
                    self.cand_ptr,
                    self.cand_ids,
                    self.frag_ptr,
                    self.frag_masses,
                    scores,
                )
                tmp = base_path.with_suffix(".bin.tmp")
                scores.tofile(tmp)
                tmp.replace(base_path)
                print(f"[cache] Val baseline scores saved in {time.time() - t0:.2f}s", flush=True)
            self.val_baseline_scores = np.memmap(
                base_path, mode="r", dtype="<f4", shape=(s_meta["total_candidates"],)
            )


@njit(cache=True, nogil=True)
def _stable_rank_of(scores: np.ndarray, tidx: int, n: int) -> int:
    ts = scores[tidx]
    rank = 1
    for i in range(n):
        if i == tidx:
            continue
        si = scores[i]
        if si > ts or (si == ts and i < tidx):
            rank += 1
    return rank


@njit(cache=True, nogil=True)
def _base_order_desc(scores: np.ndarray, n: int, out_order: np.ndarray) -> None:
    for i in range(n):
        out_order[i] = i
    for i in range(1, n):
        key_idx = out_order[i]
        key_val = scores[key_idx]
        j = i - 1
        while j >= 0:
            cur_idx = out_order[j]
            cur_val = scores[cur_idx]
            if cur_val < key_val or (cur_val == key_val and cur_idx > key_idx):
                out_order[j + 1] = cur_idx
                j -= 1
            else:
                break
        out_order[j + 1] = key_idx


@njit(cache=True, nogil=True)
def _freeze_rank_of(
    base_order: np.ndarray,
    rerank_scores: np.ndarray,
    in_tr: np.ndarray,
    tidx: int,
    n: int,
    free_slots: np.ndarray,
    free_cands: np.ndarray,
) -> int:
    n_free = 0
    for pos in range(n):
        idx = base_order[pos]
        if in_tr[idx]:
            if idx == tidx:
                return pos + 1
        else:
            free_slots[n_free] = pos
            free_cands[n_free] = idx
            n_free += 1
    # Stable descending sort of free_cands by rerank_scores (preserving base_order on ties)
    for i in range(1, n_free):
        cand = free_cands[i]
        val = rerank_scores[cand]
        j = i - 1
        while j >= 0 and rerank_scores[free_cands[j]] < val:
            free_cands[j + 1] = free_cands[j]
            j -= 1
        free_cands[j + 1] = cand
    for k in range(n_free):
        if free_cands[k] == tidx:
            return int(free_slots[k]) + 1
    return n


@njit(cache=True, nogil=True)
def _z_score_list(vals: np.ndarray, n: int, out_z: np.ndarray) -> None:
    if n < 2:
        for i in range(n):
            out_z[i] = 0.0
        return
    s = 0.0
    for i in range(n):
        s += vals[i]
    mean = s / float(n)
    ss = 0.0
    for i in range(n):
        d = vals[i] - mean
        ss += d * d
    var = ss / float(n - 1)
    if var <= 0.0:
        for i in range(n):
            out_z[i] = 0.0
        return
    inv_std = 1.0 / math.sqrt(var)
    for i in range(n):
        out_z[i] = (vals[i] - mean) * inv_std


@njit(cache=True, nogil=True, parallel=True)
def _eval_variants_numba(
    base_all: np.ndarray,
    model_all: np.ndarray,
    cits_all: np.ndarray,
    cand_ptr: np.ndarray,
    tidx_arr: np.ndarray,
    alphas: np.ndarray,
    out_ranks: np.ndarray,
    out_mem: np.ndarray,
) -> None:
    """Compute ranks for 11 variants and per-spectrum memorization accumulators in parallel."""
    n_spec = len(tidx_arr)
    n_alphas = len(alphas)
    for s in prange(n_spec):
        lo = cand_ptr[s]
        hi = cand_ptr[s + 1]
        n = int(hi - lo)
        tidx = int(tidx_arr[s])
        b_s = np.empty(MAX_CANDS_PER_LIST, dtype=np.float64)
        m_s = np.empty(MAX_CANDS_PER_LIST, dtype=np.float64)
        b_z = np.empty(MAX_CANDS_PER_LIST, dtype=np.float64)
        m_z = np.empty(MAX_CANDS_PER_LIST, dtype=np.float64)
        sc = np.empty(MAX_CANDS_PER_LIST, dtype=np.float64)
        in_tr = np.empty(MAX_CANDS_PER_LIST, dtype=np.bool_)
        base_order = np.empty(MAX_CANDS_PER_LIST, dtype=np.int32)
        free_slots = np.empty(MAX_CANDS_PER_LIST, dtype=np.int32)
        free_cands = np.empty(MAX_CANDS_PER_LIST, dtype=np.int32)

        for i in range(n):
            b_s[i] = float(base_all[lo + i])
            m_s[i] = float(model_all[lo + i])
            in_tr[i] = cits_all[lo + i]

        _z_score_list(b_s, n, b_z)
        _z_score_list(m_s, n, m_z)
        _base_order_desc(b_s, n, base_order)

        out_ranks[0, s] = _stable_rank_of(b_s, tidx, n)
        out_ranks[1, s] = _stable_rank_of(m_s, tidx, n)
        out_ranks[6, s] = _freeze_rank_of(base_order, m_s, in_tr, tidx, n, free_slots, free_cands)

        for a_i in range(n_alphas):
            a = alphas[a_i]
            for i in range(n):
                sc[i] = b_z[i] + a * m_z[i]
            out_ranks[2 + a_i, s] = _stable_rank_of(sc, tidx, n)
            out_ranks[7 + a_i, s] = _freeze_rank_of(base_order, sc, in_tr, tidx, n, free_slots, free_cands)

        # Memorization accumulators: [tr_raw, tr_z, tr_b, neg_tr_raw, neg_tr_z, neg_tr_b, neg_tr_cnt,
        # neg_oth_raw, neg_oth_z, neg_oth_b, neg_oth_cnt, within_diff, within_flag]
        out_mem[s, 0] = m_s[tidx]
        out_mem[s, 1] = m_z[tidx]
        out_mem[s, 2] = b_s[tidx]
        ntr_r = 0.0
        ntr_z = 0.0
        ntr_b = 0.0
        ntr_c = 0.0
        noth_r = 0.0
        noth_z = 0.0
        noth_b = 0.0
        noth_c = 0.0
        for i in range(n):
            if i == tidx:
                continue
            if in_tr[i]:
                ntr_r += m_s[i]
                ntr_z += m_z[i]
                ntr_b += b_s[i]
                ntr_c += 1.0
            else:
                noth_r += m_s[i]
                noth_z += m_z[i]
                noth_b += b_s[i]
                noth_c += 1.0
        out_mem[s, 3] = ntr_r
        out_mem[s, 4] = ntr_z
        out_mem[s, 5] = ntr_b
        out_mem[s, 6] = ntr_c
        out_mem[s, 7] = noth_r
        out_mem[s, 8] = noth_z
        out_mem[s, 9] = noth_b
        out_mem[s, 10] = noth_c
        if ntr_c > 0.0 and noth_c > 0.0:
            out_mem[s, 11] = (ntr_z / ntr_c) - (noth_z / noth_c)
            out_mem[s, 12] = 1.0
        else:
            out_mem[s, 11] = 0.0
            out_mem[s, 12] = 0.0


def _evaluate_scores_on_val(val_split: MemmapSplit, model_scores: np.ndarray) -> dict[str, Any]:
    """Compute baseline, model-only, alpha blends, FREEZE variants, and memorization stats on val."""
    n_spec = val_split.n_spectra
    base_all = np.asarray(val_split.val_baseline_scores, dtype=np.float32)
    cits_all = np.asarray(val_split.cand_in_train_split, dtype=bool)
    nc_arr = val_split.n_candidates
    has_neg_tr = val_split.has_val_neg_in_train

    variant_names = [
        "baseline",
        "model_only",
        "blend_0.25",
        "blend_0.5",
        "blend_1.0",
        "blend_2.0",
        "freeze_model_only",
        "freeze_blend_0.25",
        "freeze_blend_0.5",
        "freeze_blend_1.0",
        "freeze_blend_2.0",
    ]
    out_ranks = np.empty((len(variant_names), n_spec), dtype=np.int32)
    out_mem = np.empty((n_spec, 13), dtype=np.float64)
    alphas_arr = np.array(ALPHAS, dtype=np.float64)

    _eval_variants_numba(
        base_all,
        np.asarray(model_scores, dtype=np.float32),
        cits_all,
        val_split.cand_ptr,
        val_split.truth_index,
        alphas_arr,
        out_ranks,
        out_mem,
    )

    variants_report = {
        name: compute_mrr_metrics(nc_arr, out_ranks[i], has_val_neg_in_train=has_neg_tr, top_k=TOP_K)
        for i, name in enumerate(variant_names)
    }
    sums = out_mem.sum(axis=0)
    neg_tr_cnt = int(sums[6])
    neg_other_cnt = int(sums[10])
    within_cnt = int(sums[12])
    memorization = {
        "truth_unknown_in_train_count": int(n_spec),
        "truth_mean_raw_score": round(float(sums[0]) / max(1, n_spec), 6),
        "truth_mean_z_score": round(float(sums[1]) / max(1, n_spec), 6),
        "truth_mean_baseline": round(float(sums[2]) / max(1, n_spec), 6),
        "neg_in_train_count": neg_tr_cnt,
        "neg_in_train_mean_raw_score": round(float(sums[3]) / max(1, neg_tr_cnt), 6),
        "neg_in_train_mean_z_score": round(float(sums[4]) / max(1, neg_tr_cnt), 6),
        "neg_in_train_mean_baseline": round(float(sums[5]) / max(1, neg_tr_cnt), 6),
        "neg_other_count": neg_other_cnt,
        "neg_other_mean_raw_score": round(float(sums[7]) / max(1, neg_other_cnt), 6),
        "neg_other_mean_z_score": round(float(sums[8]) / max(1, neg_other_cnt), 6),
        "neg_other_mean_baseline": round(float(sums[9]) / max(1, neg_other_cnt), 6),
        "within_list_pairs_with_both_negs": within_cnt,
        "within_list_mean_z_diff_in_train_minus_other": round(float(sums[11]) / max(1, within_cnt), 6),
    }
    return {"variants": variants_report, "memorization": memorization}


def verify_val_baseline(val_split: MemmapSplit) -> dict[str, Any]:
    """Verify exact MRR@25 parity against T-099 baseline (0.432385)."""
    res = _evaluate_scores_on_val(val_split, np.asarray(val_split.val_baseline_scores, dtype=np.float32))
    base_rep = res["variants"]["baseline"]
    print(
        f"[baseline verify] val n={base_rep['n_val_spectra']} | MRR@25={base_rep['mrr_25']:.6f} | Top-1={base_rep['top1']:.6f}",
        flush=True,
    )
    return base_rep


class BatchWorkspace:
    """Pre-allocated reusable numpy buffers for Numba batch preparation."""

    def __init__(self, batch_size: int):
        self.bsz = batch_size
        n_cand_max = batch_size * MAX_CANDS_PER_LIST
        self.pmz = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
        self.pint = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
        self.pmask = np.zeros((batch_size, MAX_PEAKS), dtype=bool)
        self.cmask = np.zeros((batch_size, MAX_CANDS_PER_LIST), dtype=bool)
        self.fp = np.zeros((n_cand_max, FP_DIM), dtype=np.uint8)
        self.base = np.zeros((batch_size, MAX_CANDS_PER_LIST), dtype=np.float32)
        self.ind = np.zeros((batch_size, MAX_CANDS_PER_LIST, MAX_PEAKS, 3), dtype=np.uint8)
        self.n_frags = np.zeros(n_cand_max, dtype=np.int32)

    def build(
        self, split: MemmapSplit, spec_indices: np.ndarray, peak_indices: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Build one batch. peak_indices takes the peaks from other spectra (swap ablation)."""
        bsz = len(spec_indices)
        max_c = int(split.n_candidates[spec_indices].max())
        n_cand = bsz * max_c
        self.pmz[:bsz].fill(0.0)
        self.pint[:bsz].fill(0.0)
        self.pmask[:bsz].fill(False)
        self.cmask[:bsz, :max_c].fill(False)
        self.fp[:n_cand].fill(0)
        self.base[:bsz, :max_c].fill(0.0)
        self.ind[:bsz, :max_c].fill(0)
        self.n_frags[:n_cand].fill(0)

        spec_arr = spec_indices.astype(np.int64, copy=False)
        peak_arr = spec_arr if peak_indices is None else peak_indices.astype(np.int64, copy=False)
        _prepare_batch_numba(
            spec_arr,
            peak_arr,
            split.polarity_sign,
            split.n_peaks,
            split.peak_ptr,
            split.peak_mz,
            split.peak_int,
            split.cand_ptr,
            split.cand_ids,
            split.frag_ptr,
            split.frag_masses,
            split.fp_ptr,
            split.fp_idx,
            split.fp_cnt,
            self.pmz[:bsz],
            self.pint[:bsz],
            self.pmask[:bsz],
            self.cmask[:bsz, :max_c],
            self.fp[:n_cand],
            self.base[:bsz, :max_c],
            self.ind[:bsz, :max_c],
            self.n_frags[:n_cand],
        )
        offsets = np.zeros(n_cand + 1, dtype=np.int64)
        np.cumsum(self.n_frags[:n_cand], out=offsets[1:])
        total_frags = int(offsets[-1])
        flat_mz = np.empty(total_frags, dtype=np.float32)
        cand_idx = np.empty(total_frags, dtype=np.int32)
        if total_frags > 0:
            _pack_frags_numba(
                spec_arr,
                split.cand_ptr,
                split.cand_ids,
                split.polarity_sign,
                max_c,
                split.frag_ptr,
                split.frag_masses,
                offsets[:-1],
                flat_mz,
                cand_idx,
            )

        return {
            "spec_indices": spec_indices,
            "pmz": self.pmz[:bsz].copy(),
            "pint": self.pint[:bsz].copy(),
            "pmask": self.pmask[:bsz].copy(),
            "cmask": self.cmask[:bsz, :max_c].copy(),
            "fp": self.fp[:n_cand].reshape(bsz, max_c, FP_DIM).copy(),
            "base": self.base[:bsz, :max_c].copy(),
            "ind": self.ind[:bsz, :max_c].copy(),
            "flat_mz": flat_mz,
            "cand_idx": cand_idx,
            "truth_index": split.truth_index[spec_indices].astype(np.int64),
            "n_cands": split.n_candidates[spec_indices].astype(np.int64),
        }


def iter_prefetched_batches(
    split: MemmapSplit, spec_order: np.ndarray, batch_size: int, peak_perm: np.ndarray | None = None
):
    """Yield CPU-prepared batches 2 steps ahead via GIL-releasing Numba worker thread."""
    ws_pool = [BatchWorkspace(batch_size), BatchWorkspace(batch_size), BatchWorkspace(batch_size)]
    q: queue.Queue = queue.Queue(maxsize=2)
    stop_flag = object()

    def producer() -> None:
        try:
            for b_i, start in enumerate(range(0, len(spec_order), batch_size)):
                ws = ws_pool[b_i % len(ws_pool)]
                chunk = spec_order[start : start + batch_size]
                batch = ws.build(split, chunk, None if peak_perm is None else peak_perm[chunk])
                q.put(batch)
        finally:
            q.put(stop_flag)

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(producer)
        while True:
            item = q.get()
            if item is stop_flag:
                break
            yield item
        fut.result()


def _batch_to_device(batch: dict[str, np.ndarray], device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(batch["pmz"]).to(device, non_blocking=True),
        torch.from_numpy(batch["pint"]).to(device, non_blocking=True),
        torch.from_numpy(batch["pmask"]).to(device, non_blocking=True),
        torch.from_numpy(batch["cmask"]).to(device, non_blocking=True),
        torch.from_numpy(batch["fp"]).to(device, non_blocking=True),
        torch.from_numpy(batch["base"]).to(device, non_blocking=True),
        torch.from_numpy(batch["ind"]).to(device, non_blocking=True),
        torch.from_numpy(batch["flat_mz"]).to(device, non_blocking=True),
        torch.from_numpy(batch["cand_idx"]).to(device, non_blocking=True).long(),
        torch.from_numpy(batch["truth_index"]).to(device, non_blocking=True),
    )


def sample_epoch_spectra(train_split: MemmapSplit, epoch: int, fraction: float = 1.0) -> np.ndarray:
    """Draw 1 random spectrum per train structure and shuffle deterministically."""
    rng = np.random.default_rng(SEED + epoch)
    ptr = train_split.struct_ptr
    counts = ptr[1:] - ptr[:-1]
    offsets = (rng.random(len(counts)) * counts).astype(np.int64)
    sampled = train_split.struct_spec_ids[ptr[:-1] + offsets]
    perm = rng.permutation(len(sampled))
    sampled = sampled[perm]
    if fraction < 1.0:
        n_keep = max(1, int(round(len(sampled) * fraction)))
        sampled = sampled[:n_keep]
    return sampled


@torch.inference_mode()
def predict_val_scores(
    model: RerankerModel,
    val_split: MemmapSplit,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run mixed-precision inference across all val spectra and return flat candidate score array."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    scores_all = np.empty(len(val_split.cand_ids), dtype=np.float32)
    order = np.random.default_rng(SEED).permutation(val_split.n_spectra)
    cand_ptr = val_split.cand_ptr
    n_batches = (len(order) + batch_size - 1) // batch_size
    t0 = time.time()

    for b_idx, batch in enumerate(iter_prefetched_batches(val_split, order, batch_size), 1):
        pmz, pint, pmask, _, fp_u8, base, ind, flat_mz, cand_idx, _ = _batch_to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind)
        logits_np = logits.float().cpu().numpy()
        s_indices = batch["spec_indices"]
        n_cands = batch["n_cands"]
        for row_i, s_idx in enumerate(s_indices):
            lo = int(cand_ptr[int(s_idx)])
            nc = int(n_cands[row_i])
            scores_all[lo : lo + nc] = logits_np[row_i, :nc]
        if b_idx % 1500 == 0 or b_idx == n_batches:
            print(f"  [val] batch {b_idx:04d}/{n_batches} | {time.time() - t0:.1f}s", flush=True)
    return scores_all


def build_other_molecule_derangement(val_split: MemmapSplit, seed: int = SEED + 999) -> np.ndarray:
    """Deterministic permutation of val spectra where every index maps to a different truth molecule."""
    n_spec = val_split.n_spectra
    truth_cids = np.array(
        [val_split.cand_ids[int(val_split.cand_ptr[i]) + int(val_split.truth_index[i])] for i in range(n_spec)],
        dtype=np.int64,
    )
    assert len(np.unique(truth_cids)) >= 2, "Need at least 2 distinct truth molecules for no-spectrum ablation"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_spec)
    for b in np.flatnonzero(truth_cids[perm] == truth_cids):
        bi = int(b)
        for _ in range(1000):
            j = int(rng.integers(n_spec))
            if truth_cids[perm[j]] != truth_cids[bi] and truth_cids[perm[bi]] != truth_cids[j]:
                perm[bi], perm[j] = perm[j], perm[bi]
                break
        else:
            for j in range(n_spec):
                if truth_cids[perm[j]] != truth_cids[bi] and truth_cids[perm[bi]] != truth_cids[j]:
                    perm[bi], perm[j] = perm[j], perm[bi]
                    break
    assert np.all(truth_cids[perm] != truth_cids), "Failed to construct molecule derangement"
    return perm


@torch.inference_mode()
def predict_val_scores_no_spectrum(
    model: RerankerModel,
    val_split: MemmapSplit,
    device: torch.device,
    batch_size: int,
    seed: int = SEED + 999,
    recompute_match: bool = False,
) -> np.ndarray:
    """Spectrum-blind ablation: every list is scored with the spectrum of another molecule.

    Default: baseline_score and matching indicators are set to zero.
    recompute_match: they are recomputed against the wrong spectrum instead.
    """
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    perm = build_other_molecule_derangement(val_split, seed=seed)
    scores_all = np.empty(len(val_split.cand_ids), dtype=np.float32)
    order = np.random.default_rng(SEED).permutation(val_split.n_spectra)
    cand_ptr = val_split.cand_ptr
    n_batches = (len(order) + batch_size - 1) // batch_size
    tag = "val swap" if recompute_match else "val no-spec"
    t0 = time.time()

    for b_idx, batch in enumerate(iter_prefetched_batches(val_split, order, batch_size, peak_perm=perm), 1):
        pmz, pint, pmask, _, fp_u8, base, ind, flat_mz, cand_idx, _ = _batch_to_device(batch, device)
        if not recompute_match:
            base = torch.zeros_like(base)
            ind = torch.zeros_like(ind)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind)
        logits_np = logits.float().cpu().numpy()
        s_indices = batch["spec_indices"]
        n_cands = batch["n_cands"]
        for row_i, s_idx in enumerate(s_indices):
            lo = int(cand_ptr[int(s_idx)])
            nc = int(n_cands[row_i])
            scores_all[lo : lo + nc] = logits_np[row_i, :nc]
        if b_idx % 1500 == 0 or b_idx == n_batches:
            print(f"  [{tag}] batch {b_idx:04d}/{n_batches} | {time.time() - t0:.1f}s", flush=True)
    return scores_all


@torch.inference_mode()
def calibrate_spectrum_center(
    model: RerankerModel,
    split: MemmapSplit,
    device: torch.device,
    batch_size: int,
    fraction: float = 0.25,
) -> int:
    """Set the centering mean to the eval-mode mean over train spectra (1 per structure).

    The running mean of training is taken with dropout on, so it is off in eval mode.
    """
    if not model.centered:
        return 0
    model.eval()
    spec_order = sample_epoch_spectra(split, epoch=0, fraction=fraction)
    total = torch.zeros_like(model.interaction.center.running_mean, dtype=torch.float64)
    for batch in iter_prefetched_batches(split, spec_order, batch_size):
        pmz, pint, pmask = _batch_to_device(batch, device)[:3]
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            spec_emb, _ = model.spectrum_encoder(pmz, pint, pmask)
            proj = model.interaction.spec_proj(spec_emb)
        total += proj.double().sum(dim=0)
    model.interaction.center.running_mean.copy_((total / len(spec_order)).float())
    print(f"[center] calibrated on {len(spec_order)} train spectra", flush=True)
    return int(len(spec_order))


def random_order_mrr(n_candidates: np.ndarray, top_k: int = TOP_K) -> float:
    """Expected MRR@top_k when the truth rank is uniform in each list."""
    harmonic = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, top_k + 1))])
    n = np.asarray(n_candidates, dtype=np.int64)
    return float(np.mean(harmonic[np.minimum(n, top_k)] / np.maximum(n, 1)))


def run_spectrum_ablations(
    model: RerankerModel,
    val_split: MemmapSplit,
    val_dir: Path,
    device: torch.device,
    batch_size: int,
    full_scores: np.ndarray,
    full_eval: dict[str, Any],
    bench_formulas: set[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run both spectrum-blind ablations and return (summary, no_spectrum_eval, swap_eval)."""
    no_spec_scores = predict_val_scores_no_spectrum(model, val_split, device, batch_size)
    no_spec_eval = _evaluate_scores_on_val(val_split, no_spec_scores)
    swap_scores = predict_val_scores_no_spectrum(model, val_split, device, batch_size, recompute_match=True)
    swap_eval = _evaluate_scores_on_val(val_split, swap_scores)
    summary = compute_v2_ablation_and_sampling_stats(
        val_split, val_dir, full_scores, no_spec_scores, full_eval, no_spec_eval, bench_formulas
    )
    summary["random_order_mrr25"] = round(random_order_mrr(val_split.n_candidates), 6)
    summary["model_swapped_spectrum_mrr25"] = float(swap_eval["variants"]["model_only"]["mrr_25"])
    summary["model_swapped_spectrum_top1"] = float(swap_eval["variants"]["model_only"]["top1"])
    summary["no_spectrum_minus_random_mrr25"] = round(
        summary["model_no_spectrum_mrr25"] - summary["random_order_mrr25"], 6
    )
    return summary, no_spec_eval, swap_eval


def compute_v2_ablation_and_sampling_stats(
    val_split: MemmapSplit,
    val_dir: Path,
    full_scores: np.ndarray,
    no_spec_scores: np.ndarray,
    full_eval: dict[str, Any],
    no_spec_eval: dict[str, Any],
    bench_formulas: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize full vs no-spectrum ablation, bench-formula stratum, and pop vs uniform negative scores."""
    full_mrr = float(full_eval["variants"]["model_only"]["mrr_25"])
    no_spec_mrr = float(no_spec_eval["variants"]["model_only"]["mrr_25"])
    base_mrr = float(full_eval["variants"]["baseline"]["mrr_25"])
    delta = round(full_mrr - no_spec_mrr, 6)

    out: dict[str, Any] = {
        "model_full_mrr25": full_mrr,
        "model_full_top1": float(full_eval["variants"]["model_only"]["top1"]),
        "model_no_spectrum_mrr25": no_spec_mrr,
        "model_no_spectrum_top1": float(no_spec_eval["variants"]["model_only"]["top1"]),
        "baseline_mrr25": base_mrr,
        "baseline_top1": float(full_eval["variants"]["baseline"]["top1"]),
        "full_minus_no_spectrum_mrr25": delta,
        "passes_ablation_015": bool(delta >= 0.15),
    }

    val_parts = sorted(val_dir.glob("part_*.parquet"))
    if not val_parts:
        return out
    schema_cols = pl.read_parquet_schema(val_parts[0])
    want_cols = ["formula", "truth_index", "n_candidates"]
    has_mode = "candidate_sampling_mode" in schema_cols
    if has_mode:
        want_cols.append("candidate_sampling_mode")
    df_val = pl.concat([pl.read_parquet(p, columns=want_cols) for p in val_parts])
    if len(df_val) != val_split.n_spectra:
        return out

    base_all = np.asarray(val_split.val_baseline_scores, dtype=np.float32)
    cand_ptr = val_split.cand_ptr
    tidx_arr = val_split.truth_index
    nc_arr = val_split.n_candidates
    n_spec = val_split.n_spectra

    if bench_formulas:
        formulas = df_val["formula"].to_list()
        is_bench = np.array([f in bench_formulas for f in formulas], dtype=bool)
        strata: dict[str, Any] = {}
        for name, mask in (("bench_610_formulas", is_bench), ("other_val_formulas", ~is_bench)):
            if not np.any(mask):
                continue
            idxs = np.flatnonzero(mask)
            r_base, r_full, r_nospec = [], [], []
            for s in idxs:
                lo, hi = int(cand_ptr[s]), int(cand_ptr[s + 1])
                ti = int(tidx_arr[s])
                for arr, lst in ((base_all, r_base), (full_scores, r_full), (no_spec_scores, r_nospec)):
                    sc = arr[lo:hi].astype(np.float64)
                    ts = sc[ti]
                    rank = 1 + int(np.sum((sc > ts) | ((sc == ts) & (np.arange(len(sc)) < ti))))
                    lst.append(1.0 / rank if rank <= TOP_K else 0.0)
            strata[name] = {
                "n_spectra": int(len(idxs)),
                "baseline_mrr25": round(float(np.mean(r_base)), 6),
                "model_full_mrr25": round(float(np.mean(r_full)), 6),
                "model_no_spectrum_mrr25": round(float(np.mean(r_nospec)), 6),
                "full_minus_no_spectrum_mrr25": round(float(np.mean(r_full) - np.mean(r_nospec)), 6),
            }
        out["by_formula_stratum"] = strata

    if has_mode:
        modes_flat = df_val["candidate_sampling_mode"].explode().to_numpy()
        z_all = np.empty(len(full_scores), dtype=np.float64)
        for s in range(n_spec):
            lo, hi = int(cand_ptr[s]), int(cand_ptr[s + 1])
            z_all[lo:hi] = z_scores_1d(full_scores[lo:hi])
        by_mode: dict[str, Any] = {}
        for m_name in ("truth", "pop", "uni", "all"):
            m_mask = modes_flat == m_name
            if np.any(m_mask):
                by_mode[m_name] = {
                    "count": int(m_mask.sum()),
                    "mean_raw_score": round(float(full_scores[m_mask].mean()), 6),
                    "mean_z_score": round(float(z_all[m_mask].mean()), 6),
                    "mean_baseline": round(float(base_all[m_mask].mean()), 6),
                }
        out["scores_by_sampling_mode"] = by_mode
    return out


BLIND_SHIFTS = (1, 2, 3)
BLIND_RANK_TEMPERATURE = 0.1
BLIND_RANK_WEIGHT = 12.0


def _blind_truth_stats(scores: torch.Tensor, mask_f: torch.Tensor, targets: torch.Tensor):
    """Within-list z-score and soft rank quantile of the truth for one set of scores."""
    n_safe = mask_f.sum(dim=1).clamp(min=1.0)
    sc = scores.float() * mask_f
    mean = sc.sum(dim=1) / n_safe
    std = torch.sqrt((((sc - mean.unsqueeze(1)) ** 2) * mask_f).sum(dim=1) / n_safe + 1e-8)
    truth = sc.gather(1, targets.unsqueeze(1))
    above = torch.sigmoid((sc - truth) / (BLIND_RANK_TEMPERATURE * std.unsqueeze(1))) * mask_f
    quantile = above.sum(dim=1) / n_safe
    return (truth.squeeze(1) - mean) / std, quantile


def blind_truth_loss(wrong_scores: list[torch.Tensor], cmask: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Penalty on the truth standing out when each list is scored with the spectrum of another molecule.

    The truth must behave like a candidate drawn at random: its within-list z-score has mean 0
    and mean square (n-1)/n, and its soft rank quantile is uniform over the batch (squared
    distance between sorted quantiles and a uniform grid). The second term stops the model from
    sending the truth to either end of the list. Scale free, so shrinking the scores does not lower it.
    """
    mask_f = cmask.float()
    n_cands = mask_f.sum(dim=1)
    keep = n_cands >= 3
    if not bool(keep.any()):
        return wrong_scores[0].new_zeros(())
    stats = [_blind_truth_stats(scores, mask_f, targets) for scores in wrong_scores]
    z = torch.cat([z_one[keep] for z_one, _ in stats])
    quantile = torch.sort(torch.cat([q_one[keep] for _, q_one in stats])).values
    grid = (torch.arange(len(quantile), device=quantile.device, dtype=quantile.dtype) + 0.5) / len(quantile)
    target_sq = ((n_cands - 1.0) / n_cands.clamp(min=1.0))[keep].mean()
    moments = z.mean() ** 2 + ((z**2).mean() - target_sq) ** 2
    return moments + BLIND_RANK_WEIGHT * ((quantile - grid) ** 2).mean()


def batch_truth_ranks(scores: torch.Tensor, cmask: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Stable 1-based rank of the truth in each list (ties go to the lower index)."""
    sc = scores.float().masked_fill(~cmask, float("-inf"))
    truth = sc.gather(1, targets.unsqueeze(1))
    pos = torch.arange(sc.shape[1], device=sc.device).unsqueeze(0)
    ahead = (sc > truth) | ((sc == truth) & (pos < targets.unsqueeze(1)))
    return 1 + (ahead & cmask).sum(dim=1)


def mrr_from_ranks(ranks: np.ndarray, top_k: int = TOP_K) -> float:
    """MRR@top_k of 1-based truth ranks."""
    r = np.asarray(ranks, dtype=np.float64)
    return float(np.mean(np.where(r <= top_k, 1.0 / np.maximum(r, 1.0), 0.0)))


PRIOR_TABLE_NAME = "train_prior_table.npy"


class FrozenPrior:
    """Cross-fitted spectrum-free prior added to the reranker logits during training only.

    Fold k was trained without the formulas of fold k, so each train list is scored by the
    model that never saw it, as will be the case for every list outside the train set.
    """

    def __init__(self, prior_dir: Path, device: torch.device):
        fold_dirs = sorted(prior_dir.glob("fold_*"))
        if not fold_dirs:
            raise FileNotFoundError(f"no fold_* bundle in {prior_dir}")
        self.models = [load_prior_bundle(d, device) for d in fold_dirs]
        self.spec_fold = np.load(prior_dir / "train_spec_fold.npy")
        table_path = prior_dir / PRIOR_TABLE_NAME
        self.table = np.load(table_path) if table_path.exists() else None
        self.device = device

    def table_logits(self, split: MemmapSplit, spec_indices: np.ndarray, n_cols: int) -> torch.Tensor:
        """(B, n_cols) held-out prior logits read from the precomputed table, 0 on padding."""
        out = np.zeros((len(spec_indices), n_cols), dtype=np.float32)
        for row, spec in enumerate(spec_indices):
            lo = int(split.cand_ptr[spec])
            n = min(int(split.cand_ptr[spec + 1]) - lo, n_cols)
            pol = int(split.polarity_sign[spec] > 0)
            out[row, :n] = self.table[split.cand_ids[lo : lo + n], pol, int(self.spec_fold[spec])]
        assert np.isfinite(out).all(), "prior table has no score for a train candidate"
        return torch.from_numpy(out).to(self.device)

    def train_logits(
        self, split: MemmapSplit, spec_indices: np.ndarray, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor
    ) -> torch.Tensor:
        """Held-out prior logits of train lists, from the table when it exists."""
        if self.table is not None:
            return self.table_logits(split, spec_indices, fp.shape[1])
        return self.held_out_logits(spec_indices, fp, flat_mz, cand_idx)

    def _all_folds(self, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            return torch.stack([m(fp, flat_mz, cand_idx=cand_idx).float() for m in self.models])

    def held_out_logits(
        self, spec_indices: np.ndarray, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor
    ) -> torch.Tensor:
        """(B, C) prior logits of train lists, each from the fold model that did not train on it."""
        stacked = self._all_folds(fp, flat_mz, cand_idx)
        folds = torch.from_numpy(self.spec_fold[spec_indices].astype(np.int64)).to(self.device)
        index = folds.view(1, -1, 1).expand(1, stacked.shape[1], stacked.shape[2])
        return stacked.gather(0, index).squeeze(0)

    def mean_logits(self, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        """(B, C) mean prior logits over folds, for lists outside the train set."""
        return self._all_folds(fp, flat_mz, cand_idx).mean(dim=0)


@torch.inference_mode()
def quick_blind_mrr(
    model: RerankerModel,
    val_split: MemmapSplit,
    device: torch.device,
    batch_size: int,
    subset: np.ndarray,
    perm: np.ndarray,
) -> dict[str, float]:
    """No-spectrum and swapped-spectrum MRR@25 of the model on a fixed subset of val lists."""
    model.eval()
    out: dict[str, float] = {"random": round(random_order_mrr(val_split.n_candidates[subset]), 6)}
    for name, recompute in (("no_spectrum", False), ("swapped", True)):
        ranks: list[np.ndarray] = []
        for batch in iter_prefetched_batches(val_split, subset, batch_size, peak_perm=perm):
            pmz, pint, pmask, cmask, fp_u8, base, ind, flat_mz, cand_idx, targets = _batch_to_device(batch, device)
            if not recompute:
                base = torch.zeros_like(base)
                ind = torch.zeros_like(ind)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind)
            ranks.append(batch_truth_ranks(logits, cmask, targets).cpu().numpy())
        out[name] = round(mrr_from_ranks(np.concatenate(ranks)), 6)
    return out


def train_one_epoch(
    model: RerankerModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_split: MemmapSplit,
    spec_order: np.ndarray,
    device: torch.device,
    batch_size: int,
    deadline: float | None = None,
    blind_weight: float = 0.0,
    prior: FrozenPrior | None = None,
) -> tuple[float, float, int, bool]:
    """Train 1 epoch (or partial if deadline hit) with listwise softmax loss and AMP.

    With a prior, the loss is taken on model logits plus frozen prior logits (product of experts).
    """
    model.train()
    loss_sum = 0.0
    blind_sum = 0.0
    n_lists = 0
    n_batches = (len(spec_order) + batch_size - 1) // batch_size
    t0 = time.time()
    stopped_early = False

    for b_idx, batch in enumerate(iter_prefetched_batches(train_split, spec_order, batch_size), 1):
        if deadline is not None and time.monotonic() > deadline:
            stopped_early = True
            break
        pmz, pint, pmask, cmask, fp_u8, base, ind, flat_mz, cand_idx, targets = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        use_blind = blind_weight > 0.0 and len(targets) > max(BLIND_SHIFTS)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(
                pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind,
                blind_shifts=BLIND_SHIFTS if use_blind else (),
            )
        logits, wrong = out if use_blind else (out, [])
        logits_f = logits.float()
        if prior is not None:
            logits_f = logits_f + prior.train_logits(train_split, batch["spec_indices"], fp_u8, flat_mz, cand_idx)
        loss = F.cross_entropy(logits_f.masked_fill(~cmask, -1e9), targets)
        total_loss = loss
        if use_blind:
            blind = blind_truth_loss(wrong, cmask, targets)
            total_loss = loss + blind_weight * blind
            blind_sum += float(blind.detach()) * len(targets)

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        bsz = len(targets)
        loss_sum += float(loss.detach()) * bsz
        n_lists += bsz

        if b_idx % 800 == 0 or b_idx == n_batches:
            el = time.time() - t0
            print(
                f"  batch {b_idx:04d}/{n_batches} | loss {loss_sum / max(1, n_lists):.4f} | "
                f"blind {blind_sum / max(1, n_lists):.4f} | "
                f"{n_lists / max(1e-6, el):.0f} lists/s | {el:.1f}s",
                flush=True,
            )

    return loss_sum / max(1, n_lists), time.time() - t0, n_lists, stopped_early


def measure_pilot_5pct(
    train_split: MemmapSplit,
    val_split: MemmapSplit,
    device: torch.device,
    batch_size: int,
    lr: float,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure train+val time on 5% of train structures and extrapolate full epoch duration."""
    print("\n=== 5% PILOT TIMING BENCHMARK ===", flush=True)
    set_all_seeds(SEED)
    model = RerankerModel(model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    pilot_order = sample_epoch_spectra(train_split, epoch=0, fraction=0.05)
    t_tr0 = time.time()
    p_loss, _, p_n, _ = train_one_epoch(model, opt, scaler, train_split, pilot_order, device, batch_size)
    t_tr = time.time() - t_tr0

    # Measure val speed on 5% of val spectra
    val_sub_n = max(1, int(round(val_split.n_spectra * 0.05)))
    val_sub_order = np.random.default_rng(SEED).permutation(val_split.n_spectra)[:val_sub_n]
    model.eval()
    t_va0 = time.time()
    val_batch_size = batch_size
    with torch.inference_mode():
        for batch in iter_prefetched_batches(val_split, val_sub_order, val_batch_size):
            pmz, pint, pmask, _, fp_u8, base, ind, flat_mz, cand_idx, _ = _batch_to_device(batch, device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _ = model(pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind)
    t_va = time.time() - t_va0

    est_train_ep = t_tr * (train_split.n_structs / len(pilot_order))
    est_val_ep = t_va * (val_split.n_spectra / val_sub_n)
    est_full_ep = est_train_ep + est_val_ep
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0

    del model, opt, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "pilot_train_lists": int(len(pilot_order)),
        "pilot_train_loss": round(p_loss, 4),
        "pilot_train_seconds": round(t_tr, 2),
        "pilot_val_lists": int(val_sub_n),
        "pilot_val_seconds": round(t_va, 2),
        "extrapolated_train_epoch_seconds": round(est_train_ep, 1),
        "extrapolated_val_seconds": round(est_val_ep, 1),
        "extrapolated_total_epoch_seconds": round(est_full_ep, 1),
        "extrapolated_total_epoch_minutes": round(est_full_ep / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def _load_bench_formulas_optional() -> set[str]:
    s1 = ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s1.csv"
    s2 = ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s2.csv"
    if not (s1.is_file() and s2.is_file()):
        return set()
    d1 = pl.read_csv(s1, columns=["formula"])["formula"].to_list()
    d2 = pl.read_csv(s2, columns=["formula"])["formula"].to_list()
    return set(d1) | set(d2)


def run_training(args: argparse.Namespace) -> None:
    t_global_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    model_cfg = default_model_config()
    model_cfg["canonicalize_tautomer"] = bool(args.canonicalize_tautomer)
    model_cfg["cand_path"] = args.cand_path
    if args.blind_weight > 0.0 and args.cand_path != "centered":
        raise SystemExit("--blind-weight needs --cand-path centered")

    build_candidate_cache(data_dir / "fragments_cache", cache_dir, workers=args.workers)
    build_split_cache("train", data_dir / "train", cache_dir)
    build_split_cache("val", data_dir / "val", cache_dir)

    val_split = MemmapSplit(cache_dir, "val")
    baseline_rep = verify_val_baseline(val_split)
    if args.build_cache_only:
        return

    train_split = MemmapSplit(cache_dir, "train")
    bench_formulas = _load_bench_formulas_optional()
    if args.eval_only:
        model = load_model_bundle(out_dir, device=device)
        val_scores = predict_val_scores(model, val_split, device, batch_size=args.batch_size)
        eval_report = _evaluate_scores_on_val(val_split, val_scores)
        ablation, no_spec_eval, swap_eval = run_spectrum_ablations(
            model, val_split, data_dir / "val", device, args.batch_size, val_scores, eval_report, bench_formulas
        )
        cpu_bench = benchmark_cpu_25_candidates(out_dir)
        payload = {
            "eval": eval_report,
            "no_spectrum_eval": no_spec_eval,
            "swapped_spectrum_eval": swap_eval,
            "ablation": ablation,
            "cpu_25_cand": cpu_bench,
        }
        (out_dir / "eval_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"ablation": ablation, "memorization": eval_report["memorization"], "cpu_25_cand": cpu_bench}, indent=2), flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "best_checkpoint.pt"
    last_ckpt_path = out_dir / "last_checkpoint.pt"
    pilot_path = out_dir / "pilot_5pct.json"

    resuming = args.resume and last_ckpt_path.exists()
    if resuming and pilot_path.exists():
        pilot_stats = json.loads(pilot_path.read_text(encoding="utf-8"))
    elif resuming:
        pilot_stats = {"extrapolated_total_epoch_seconds": 900.0}
    else:
        pilot_stats = measure_pilot_5pct(train_split, val_split, device, args.batch_size, args.lr, model_config=model_cfg)
        pilot_path.write_text(json.dumps(pilot_stats, indent=2), encoding="utf-8")
    if args.pilot_only:
        return

    set_all_seeds(SEED)
    model = RerankerModel(model_cfg).to(device)
    if args.init_from and not resuming:
        state = torch.load(Path(args.init_from) / "state_dict.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Initial weights from {args.init_from}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    prior = FrozenPrior(Path(args.prior_dir), device) if args.prior_dir else None
    if prior is not None:
        assert len(prior.spec_fold) == train_split.n_spectra, "prior folds do not match the train cache"
        source = "table" if prior.table is not None else "models"
        print(f"Frozen prior: {len(prior.models)} folds from {args.prior_dir} ({source})", flush=True)
    blind_subset = np.random.default_rng(SEED + 7).permutation(val_split.n_spectra)[: args.blind_check_lists]
    blind_perm = build_other_molecule_derangement(val_split) if len(blind_subset) else None

    start_epoch = 1
    best_val_mrr = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    prior_elapsed = 0.0

    if resuming:
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_mrr = float(ckpt["best_val_mrr"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve = max(0, int(ckpt["epoch"]) - best_epoch)
        hist_path = out_dir / "training_history.json"
        if hist_path.exists():
            history = [r for r in json.loads(hist_path.read_text(encoding="utf-8")) if int(r["epoch"]) <= int(ckpt["epoch"])]
            if history:
                prior_elapsed = float(history[-1].get("elapsed_total_seconds", 0.0))
        set_all_seeds(SEED + start_epoch)
        print(
            f"Resumed from epoch {ckpt['epoch']} -> starting epoch {start_epoch} "
            f"(best_epoch={best_epoch}, best_val_mrr={best_val_mrr:.6f}, patience={no_improve}/{args.patience})",
            flush=True,
        )

    budget_seconds = max(0.0, args.budget_hours * 3600.0 - prior_elapsed)
    deadline = time.monotonic() + budget_seconds - (time.time() - t_global_start)

    for epoch in range(start_epoch, args.max_epochs + 1):
        if time.monotonic() + pilot_stats["extrapolated_total_epoch_seconds"] * 0.25 > deadline:
            print(f"Budget stopping before epoch {epoch}", flush=True)
            break

        print(f"\n--- Epoch {epoch}/{args.max_epochs} (lr={optimizer.param_groups[0]['lr']:.6f}) ---", flush=True)
        spec_order = sample_epoch_spectra(train_split, epoch=epoch, fraction=1.0)
        train_loss, train_sec, n_lists, stopped_early = train_one_epoch(
            model, optimizer, scaler, train_split, spec_order, device, args.batch_size, deadline=deadline,
            blind_weight=args.blind_weight,
            prior=prior,
        )

        if stopped_early and n_lists < len(spec_order) * 0.5:
            print("Epoch interrupted early due to budget; stopping training.", flush=True)
            break

        t_val0 = time.time()
        val_scores = predict_val_scores(model, val_split, device, batch_size=args.batch_size)
        val_eval = _evaluate_scores_on_val(val_split, val_scores)
        val_sec = time.time() - t_val0

        variants = val_eval["variants"]
        mod_mrr = variants["model_only"]["mrr_25"]
        mod_top1 = variants["model_only"]["top1"]
        best_blend_name = max(variants, key=lambda k: variants[k]["mrr_25"])
        best_blend_mrr = variants[best_blend_name]["mrr_25"]

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_seconds": round(train_sec, 1),
            "val_seconds": round(val_sec, 1),
            "model_only_mrr25": mod_mrr,
            "model_only_top1": mod_top1,
            "best_variant": best_blend_name,
            "best_variant_mrr25": best_blend_mrr,
            "freeze_model_only_mrr25": variants["freeze_model_only"]["mrr_25"],
            "has_val_neg_in_train_false_mrr25": variants["model_only"]["has_val_neg_in_train_false"]["mrr_25"],
            "has_val_neg_in_train_true_mrr25": variants["model_only"]["has_val_neg_in_train_true"]["mrr_25"],
            "elapsed_total_seconds": round(prior_elapsed + (time.time() - t_global_start), 1),
        }
        if blind_perm is not None:
            rec["blind_check"] = quick_blind_mrr(model, val_split, device, args.batch_size, blind_subset, blind_perm)
            print(f"  blind check ({len(blind_subset)} val lists): {rec['blind_check']}", flush=True)
        history.append(rec)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} ({train_sec:.1f}s) | "
            f"val_mrr25={mod_mrr:.6f} (top1={mod_top1:.6f}) | "
            f"best_var={best_blend_name}:{best_blend_mrr:.6f} | val_time={val_sec:.1f}s",
            flush=True,
        )

        if mod_mrr > best_val_mrr:
            best_val_mrr = mod_mrr
            best_epoch = epoch
            no_improve = 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_ckpt_path)
            print(f"  [+] New best checkpoint saved (epoch {epoch}, MRR@25={best_val_mrr:.6f})", flush=True)
        else:
            no_improve += 1
            print(f"  [-] No improvement ({no_improve}/{args.patience})", flush=True)

        scheduler.step()
        torch.save(
            {
                "epoch": epoch,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_mrr": best_val_mrr,
                "best_epoch": best_epoch,
            },
            last_ckpt_path,
        )
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break
        if time.monotonic() > deadline:
            print("Time budget reached; stopping training.", flush=True)
            break

    # Load best checkpoint, export bundle, evaluate fully + no-spectrum ablation, and benchmark CPU 25-cand inference
    best_state = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_state)
    model.to(device).eval()
    n_center = calibrate_spectrum_center(model, train_split, device, args.batch_size)
    save_model_bundle(model, out_dir)

    final_scores = predict_val_scores(model, val_split, device, batch_size=args.batch_size)
    final_eval = _evaluate_scores_on_val(val_split, final_scores)
    ablation_stats, no_spec_eval, swap_eval = run_spectrum_ablations(
        model, val_split, data_dir / "val", device, args.batch_size, final_scores, final_eval, bench_formulas
    )
    cpu_bench = benchmark_cpu_25_candidates(out_dir)

    best_var_name = max(final_eval["variants"], key=lambda k: final_eval["variants"][k]["mrr_25"])
    best_var_mrr = final_eval["variants"][best_var_name]["mrr_25"]
    baseline_mrr = baseline_rep["mrr_25"]
    passes_bar = best_var_mrr > baseline_mrr + 0.03

    full_report = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "data_dir": str(data_dir),
        "cache_dir": str(cache_dir),
        "out_dir": str(out_dir),
        "canonicalize_tautomer": bool(args.canonicalize_tautomer),
        "cand_path": args.cand_path,
        "blind_weight": args.blind_weight,
        "init_from": args.init_from,
        "prior_dir": args.prior_dir,
        "center_calibration_spectra": n_center,
        "n_params": n_params,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "total_wall_seconds": round(prior_elapsed + (time.time() - t_global_start), 1),
        "pilot_5pct": pilot_stats,
        "best_epoch": best_epoch,
        "best_model_only_mrr25": best_val_mrr,
        "best_overall_variant": best_var_name,
        "best_overall_mrr25": best_var_mrr,
        "baseline_mrr25": baseline_mrr,
        "stop_bar_threshold": round(baseline_mrr + 0.03, 6),
        "passes_stop_bar": bool(passes_bar),
        "ablation_no_spectrum": ablation_stats,
        "history": history,
        "final_val_evaluation": final_eval,
        "no_spectrum_val_evaluation": no_spec_eval,
        "swapped_spectrum_val_evaluation": swap_eval,
        "cpu_25_candidates_benchmark": cpu_bench,
    }
    (out_dir / "train_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("\n=== FINAL REPORT SUMMARY ===", flush=True)
    print(f"Best epoch: {best_epoch} | model_only MRR@25: {best_val_mrr:.6f} | best overall ({best_var_name}): {best_var_mrr:.6f}", flush=True)
    print(f"Baseline MRR@25: {baseline_mrr:.6f} | Target > {baseline_mrr + 0.03:.6f} -> passes={passes_bar}", flush=True)
    print(f"Ablation (complet / sans_spectre / baseline): {ablation_stats}", flush=True)
    print(f"CPU 25-cand benchmark: {cpu_bench}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train spectrum-fragment reranker (T-100 / T-103).")
    parser.add_argument("--data-dir", type=str, default=str(RR_DATA_DIR))
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--out-dir", type=str, default=str(MODEL_OUT_DIR))
    parser.add_argument("--canonicalize-tautomer", action="store_true")
    parser.add_argument("--cand-path", choices=("additive", "centered"), default="additive")
    parser.add_argument("--blind-weight", type=float, default=0.0)
    parser.add_argument("--init-from", type=str, default=None, help="Model bundle to start from")
    parser.add_argument("--prior-dir", type=str, default=None, help="Frozen prior folds added to the training logits")
    parser.add_argument("--blind-check-lists", type=int, default=0, help="Val lists for the per-epoch blind check")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--budget-hours", type=float, default=6.0)
    parser.add_argument("--build-cache-only", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
