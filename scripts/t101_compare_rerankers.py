"""T-101 Step 1: Compare sanpier v1, msms-ours-v2, S65 ensemble, and our RerankerModel on 20k rr_data val spectra."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_rr import MemmapSplit, iter_prefetched_batches
from src.rr_data import MAX_WORKERS, clamp_workers
from src.rr_model import (
    TOP_K,
    compute_mrr_metrics,
    freeze_rerank_order,
    load_model_bundle,
    z_scores_1d,
)

SEED = 42
SAMPLE_SIZE = 20_000
VAL_DIR = ROOT / "data/processed/rr_data/val"
FRAG_DIR = ROOT / "data/processed/rr_data/fragments_cache"
CACHE_DIR = ROOT / "data/processed/rr_model_cache"
RR_MODEL_DIR = ROOT / "data/processed/rr_model"
TRAIN_PARQUET = ROOT / "data/raw/train.parquet"
PUB_BUNDLE = ROOT / "data/recon/casmi_spectrum_model"
OURS_BUNDLE = ROOT / "kaggle/datasets/msms-ours-v2"
OUT_JSON = ROOT / "data/processed/t101_comparison.json"

_SANPIER_FEAT = None


def _load_sanpier_bundle(bundle_dir: Path, pkg_name: str, device: torch.device):
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(bundle_dir)]
    sys.modules[pkg_name] = pkg
    loaded = {}
    for mod_name in ("features", "model"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_name}", bundle_dir / f"{mod_name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name] = mod

    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    model = loaded["model"].SpectrumCandidateModel(cfg).to(device)
    ck = torch.load(bundle_dir / "final_model.pt", map_location=device, weights_only=True)
    state = ck["state_dict"] if "state_dict" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model, loaded["features"], cfg


def _fp_worker_init(bundle_dir_str: str) -> None:
    global _SANPIER_FEAT
    bundle_dir = Path(bundle_dir_str)
    spec = importlib.util.spec_from_file_location("_sp_worker_feat", bundle_dir / "features.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SANPIER_FEAT = mod


def _fp_worker_batch(items: list[tuple[int, str, int]]) -> list[tuple[int, np.ndarray, bool]]:
    out = []
    for idx, smi, fp_bits in items:
        try:
            fp = _SANPIER_FEAT.structure(smi, fp_bits)[-1].astype(np.uint8)
            out.append((idx, fp, True))
        except Exception:
            out.append((idx, np.zeros(fp_bits, dtype=np.uint8), False))
    return out


def compute_sanpier_fps(unique_smiles: list[str], bundle_dir: Path, fp_bits: int, workers: int = MAX_WORKERS) -> tuple[np.ndarray, int]:
    """Compute binary Morgan FPs exactly via sanpier features.structure across workers."""
    n = len(unique_smiles)
    fps = np.zeros((n, fp_bits), dtype=np.uint8)
    n_workers = clamp_workers(workers)
    tasks = [(i, smi, fp_bits) for i, smi in enumerate(unique_smiles)]
    chunk_size = max(500, n // max(1, n_workers * 8))
    chunks = [tasks[i : i + chunk_size] for i in range(0, n, chunk_size)]
    failed = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_fp_worker_init, initargs=(str(bundle_dir),)) as pool:
        for res_list in pool.map(_fp_worker_batch, chunks):
            for idx, fp, ok in res_list:
                fps[idx] = fp
                if not ok:
                    failed += 1
    return fps, failed


def z_score_s65(values: np.ndarray) -> np.ndarray:
    """Exact S65 per-molecule z-score: (x - mean) / max(std(ddof=0), 1e-6)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    mean = float(np.mean(arr))
    std = max(float(np.std(arr, ddof=0)), 1e-6)
    return (arr - mean) / std


@torch.inference_mode()
def score_sanpier_sample(
    model,
    feat_mod,
    cfg: dict[str, Any],
    fps_u8: np.ndarray,
    spec_rows: list[dict[str, Any]],
    cand_u_idx_list: list[np.ndarray],
    device: torch.device,
) -> tuple[list[np.ndarray], int]:
    """Score all sampled spectra and candidate lists with a SpectrumCandidateModel bundle."""
    n_unique = len(fps_u8)
    emb_dim = int(cfg["embedding"])
    mol_embs = torch.empty((n_unique, emb_dim), dtype=torch.float32, device=device)
    for start in range(0, n_unique, 4096):
        end = min(n_unique, start + 4096)
        f_batch = torch.from_numpy(fps_u8[start:end]).to(device=device, dtype=torch.float32)
        mol_embs[start:end] = model.encode_molecules(f_batch)

    max_peaks = int(cfg["max_peaks"])
    min_peaks = int(cfg["min_peaks"])
    fp_bits = int(cfg["fp_bits"])
    temp = float(cfg["temperature"])
    fp_w = float(cfg["fp_score_weight"])

    n_spec = len(spec_rows)
    valid_indices: list[int] = []
    x_list: list[np.ndarray] = []
    len_list: list[int] = []
    meta_list: list[np.ndarray] = []
    add_list: list[int] = []
    invalid_count = 0

    for i, row in enumerate(spec_rows):
        try:
            pk, n_pk = feat_mod.peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"], max_peaks)
            if n_pk < min_peaks:
                raise ValueError("too few peaks")
            mt, ad = feat_mod.metadata(row["precursor_mz"], row["adduct"], row["ionization_mode"], row["collision_energy_ev"])
            valid_indices.append(i)
            x_list.append(pk)
            len_list.append(n_pk)
            meta_list.append(mt)
            add_list.append(ad)
        except (ValueError, TypeError):
            invalid_count += 1

    scores_out: list[np.ndarray] = [np.zeros(len(c_idx), dtype=np.float64) for c_idx in cand_u_idx_list]
    batch_sz = 256
    for start in range(0, len(valid_indices), batch_sz):
        end = min(len(valid_indices), start + batch_sz)
        x_t = torch.from_numpy(np.stack(x_list[start:end])).to(device=device, dtype=torch.float32)
        len_t = torch.tensor(len_list[start:end], device=device, dtype=torch.long)
        meta_t = torch.from_numpy(np.stack(meta_list[start:end])).to(device=device, dtype=torch.float32)
        add_t = torch.tensor(add_list[start:end], device=device, dtype=torch.long)
        Z, P = model.encode_spectra(x_t, len_t, meta_t, add_t)

        for local_i, orig_i in enumerate(valid_indices[start:end]):
            c_u = cand_u_idx_list[orig_i]
            c_u_t = torch.from_numpy(c_u).to(device=device, dtype=torch.long)
            m_sub = mol_embs[c_u_t]
            f_sub = torch.from_numpy(fps_u8[c_u]).to(device=device, dtype=torch.float32)
            cos = Z[local_i] @ m_sub.T
            fps = (P[local_i] @ f_sub.T) / fp_bits
            comb = cos / temp + fp_w * fps
            scores_out[orig_i] = comb.detach().cpu().numpy().astype(np.float64)

    return scores_out, invalid_count


@torch.inference_mode()
def score_our_model_sample(
    val_split: MemmapSplit,
    sample_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 96,
) -> list[np.ndarray]:
    """Score sampled spectra with our trained RerankerModel."""
    model = load_model_bundle(RR_MODEL_DIR, device=device)
    out_lists: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * len(sample_idx)
    pos_by_spec = {int(sid): pos for pos, sid in enumerate(sample_idx)}

    for batch in iter_prefetched_batches(val_split, sample_idx.astype(np.int64), batch_size):
        pmz = torch.from_numpy(batch["pmz"]).to(device, non_blocking=True)
        pint = torch.from_numpy(batch["pint"]).to(device, non_blocking=True)
        pmask = torch.from_numpy(batch["pmask"]).to(device, non_blocking=True)
        fp_u8 = torch.from_numpy(batch["fp"]).to(device, non_blocking=True)
        base = torch.from_numpy(batch["base"]).to(device, non_blocking=True)
        ind = torch.from_numpy(batch["ind"]).to(device, non_blocking=True)
        flat_mz = torch.from_numpy(batch["flat_mz"]).to(device, non_blocking=True)
        cand_idx = torch.from_numpy(batch["cand_idx"]).to(device, non_blocking=True).long()
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(pmz, pint, pmask, fp_u8, base, flat_mz, cand_idx=cand_idx, indicators=ind)
        logits_np = logits.float().cpu().numpy()
        for row_i, s_idx in enumerate(batch["spec_indices"]):
            nc = int(batch["n_cands"][row_i])
            pos = pos_by_spec[int(s_idx)]
            out_lists[pos] = logits_np[row_i, :nc].astype(np.float64)
    return out_lists


def evaluate_method(
    scores_list: list[np.ndarray],
    truth_indices: np.ndarray,
    n_candidates: np.ndarray,
    has_val_neg_in_train: np.ndarray,
    base_scores_list: list[np.ndarray] | None = None,
    in_train_list: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Normal or FREEZE MRR@25 and Top-1 with exact stable tie-breaking."""
    n = len(scores_list)
    ranks = np.empty(n, dtype=np.int32)
    for i in range(n):
        sc = scores_list[i]
        tidx = int(truth_indices[i])
        if base_scores_list is not None and in_train_list is not None:
            order = freeze_rerank_order(base_scores_list[i], sc, in_train_list[i])
        else:
            order = np.argsort(-sc, kind="mergesort")
        pos = int(np.flatnonzero(order == tidx)[0])
        ranks[i] = pos + 1
    return compute_mrr_metrics(n_candidates, ranks, has_val_neg_in_train=has_val_neg_in_train, top_k=TOP_K)


def check_memorization_stats(
    scores_list: list[np.ndarray],
    truth_indices: np.ndarray,
    in_train_list: list[np.ndarray],
) -> dict[str, Any]:
    """Compare mean z-score of truth, neg_in_train_split, and neg_other."""
    tr_z, ntr_z, noth_z = [], [], []
    within_diff = []
    for sc, tidx, itr in zip(scores_list, truth_indices, in_train_list):
        zs = z_scores_1d(sc)
        t = int(tidx)
        tr_z.append(float(zs[t]))
        ntr_mask = itr.copy()
        ntr_mask[t] = False
        noth_mask = ~itr
        noth_mask[t] = False
        if np.any(ntr_mask):
            ntr_z.extend(zs[ntr_mask].tolist())
        if np.any(noth_mask):
            noth_z.extend(zs[noth_mask].tolist())
        if np.any(ntr_mask) and np.any(noth_mask):
            within_diff.append(float(zs[ntr_mask].mean() - zs[noth_mask].mean()))
    return {
        "truth_mean_z": round(float(np.mean(tr_z)), 4),
        "neg_in_train_split_mean_z": round(float(np.mean(ntr_z)), 4) if ntr_z else None,
        "neg_other_mean_z": round(float(np.mean(noth_z)), 4) if noth_z else None,
        "within_list_neg_diff_z": round(float(np.mean(within_diff)), 4) if within_diff else None,
    }


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # 1. Load val metadata & sample 20,000 spectra deterministically (seed 42)
    val_parts = sorted(VAL_DIR.glob("part_*.parquet"))
    cols = [
        "spectrum_id",
        "precursor_mz",
        "adduct",
        "truth_smiles",
        "truth_index",
        "n_candidates",
        "has_val_neg_in_train",
        "candidate_inchikey14",
        "candidate_in_train_split",
    ]
    df_val = pl.concat([pl.read_parquet(p, columns=cols) for p in val_parts])
    rng = np.random.default_rng(SEED)
    sample_idx = np.sort(rng.choice(len(df_val), size=SAMPLE_SIZE, replace=False))
    df_sub = df_val[sample_idx]
    print(f"Sampled {len(df_sub)} val spectra (seed={SEED}) in {time.time() - t_start:.1f}s", flush=True)

    # 2. Extract baseline scores and verify exact alignment with cache
    val_split = MemmapSplit(CACHE_DIR, "val")
    assert len(val_split.n_candidates) == len(df_val)
    baseline_list: list[np.ndarray] = []
    in_train_list: list[np.ndarray] = []
    truth_indices = df_sub["truth_index"].to_numpy()
    n_candidates = df_sub["n_candidates"].to_numpy()
    has_val_neg = df_sub["has_val_neg_in_train"].to_numpy()

    for pos, s_idx in enumerate(sample_idx):
        lo = int(val_split.cand_ptr[int(s_idx)])
        hi = int(val_split.cand_ptr[int(s_idx) + 1])
        baseline_list.append(np.asarray(val_split.val_baseline_scores[lo:hi], dtype=np.float64))
        cits = np.asarray(val_split.cand_in_train_split[lo:hi], dtype=bool)
        in_train_list.append(cits)
        assert not cits[int(truth_indices[pos])], "Leakage: truth marked in_train_split"

    # 3. Map candidate InChIKey14 -> SMILES from fragments_cache
    t1 = time.time()
    cand_iks_lists = df_sub["candidate_inchikey14"].to_list()
    unique_iks_set = {ik for lst in cand_iks_lists for ik in lst}
    unique_iks = sorted(unique_iks_set)
    ik_to_u = {ik: i for i, ik in enumerate(unique_iks)}

    ik_to_smiles: dict[str, str] = {}
    for p in sorted(FRAG_DIR.glob("part_*.parquet")):
        df_f = pl.read_parquet(p, columns=["inchikey14", "smiles"]).filter(pl.col("inchikey14").is_in(unique_iks))
        for ik, smi in df_f.iter_rows():
            ik_to_smiles[ik] = smi
    assert len(ik_to_smiles) == len(unique_iks), f"Missing {len(unique_iks) - len(ik_to_smiles)} candidate SMILES!"
    unique_smiles = [ik_to_smiles[ik] for ik in unique_iks]
    cand_u_idx_list = [np.array([ik_to_u[ik] for ik in lst], dtype=np.int64) for lst in cand_iks_lists]
    print(f"Resolved {len(unique_smiles)} unique candidate SMILES in {time.time() - t1:.1f}s", flush=True)

    # 4. Compute sanpier 2048-bit Morgan fingerprints across 4 workers
    t2 = time.time()
    pub_fps_u8, fp_failures = compute_sanpier_fps(unique_smiles, PUB_BUNDLE, fp_bits=2048, workers=MAX_WORKERS)
    print(f"Computed sanpier FPs ({pub_fps_u8.shape}, failures={fp_failures}) in {time.time() - t2:.1f}s", flush=True)

    # 5. Load raw spectra from train.parquet by spectrum_id
    t3 = time.time()
    sample_sids = df_sub["spectrum_id"].to_numpy()
    tr_df = pl.read_parquet(
        TRAIN_PARQUET,
        columns=[
            "normalized_smiles",
            "precursor_mz",
            "adduct",
            "ionization_mode",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )[sample_sids]
    assert np.allclose(tr_df["precursor_mz"].to_numpy(), df_sub["precursor_mz"].to_numpy())
    assert tr_df["normalized_smiles"].to_list() == df_sub["truth_smiles"].to_list()
    spec_rows = tr_df.to_dicts()
    del tr_df
    print(f"Loaded 20k raw spectra from train.parquet in {time.time() - t3:.1f}s", flush=True)

    # 6. Score with public sanpier v1 and mikaso67/msms-ours-v2
    t4 = time.time()
    pub_model, pub_feat, pub_cfg = _load_sanpier_bundle(PUB_BUNDLE, "_sp_public", device)
    pub_scores, pub_invalid = score_sanpier_sample(
        pub_model, pub_feat, pub_cfg, pub_fps_u8, spec_rows, cand_u_idx_list, device
    )
    del pub_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Scored public sanpier v1 (invalid={pub_invalid}) in {time.time() - t4:.1f}s", flush=True)

    t5 = time.time()
    ours_model, ours_feat, ours_cfg = _load_sanpier_bundle(OURS_BUNDLE, "_sp_ours", device)
    ours_scores, ours_invalid = score_sanpier_sample(
        ours_model, ours_feat, ours_cfg, pub_fps_u8, spec_rows, cand_u_idx_list, device
    )
    del ours_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Scored msms-ours-v2 (invalid={ours_invalid}) in {time.time() - t5:.1f}s", flush=True)

    # 7. Score with our RerankerModel
    t6 = time.time()
    rr_scores = score_our_model_sample(val_split, sample_idx, device, batch_size=96)
    print(f"Scored our RerankerModel in {time.time() - t6:.1f}s", flush=True)

    # 8. Build ensemble S65 and combined variants
    ens_s65_scores = [0.5 * z_score_s65(p) + 0.5 * z_score_s65(o) for p, o in zip(pub_scores, ours_scores)]
    blend_05_scores = [z_scores_1d(e) + 0.5 * z_scores_1d(r) for e, r in zip(ens_s65_scores, rr_scores)]
    blend_10_scores = [z_scores_1d(e) + 1.0 * z_scores_1d(r) for e, r in zip(ens_s65_scores, rr_scores)]

    scorers = [
        ("baseline_explained", baseline_list),
        ("public_sanpier_v1", pub_scores),
        ("ours_v2", ours_scores),
        ("ensemble_s65", ens_s65_scores),
        ("our_reranker", rr_scores),
        ("our_plus_s65_a0.5", blend_05_scores),
        ("our_plus_s65_a1.0", blend_10_scores),
    ]

    results: dict[str, Any] = {}
    for name, sc_list in scorers:
        normal = evaluate_method(sc_list, truth_indices, n_candidates, has_val_neg)
        freeze_base = evaluate_method(
            sc_list, truth_indices, n_candidates, has_val_neg, base_scores_list=baseline_list, in_train_list=in_train_list
        )
        freeze_s65 = evaluate_method(
            sc_list, truth_indices, n_candidates, has_val_neg, base_scores_list=ens_s65_scores, in_train_list=in_train_list
        )
        mem = check_memorization_stats(sc_list, truth_indices, in_train_list)
        results[name] = {
            "normal": normal,
            "freeze_base": freeze_base,
            "freeze_s65": freeze_s65,
            "memorization": mem,
        }

    ens_freeze_base = results["ensemble_s65"]["freeze_base"]["mrr_25"]
    ens_freeze_s65 = results["ensemble_s65"]["freeze_s65"]["mrr_25"]
    best_our_freeze_base = max(
        results[k]["freeze_base"]["mrr_25"] for k in ("our_reranker", "our_plus_s65_a0.5", "our_plus_s65_a1.0")
    )
    best_our_freeze_s65 = max(
        results[k]["freeze_s65"]["mrr_25"] for k in ("our_reranker", "our_plus_s65_a0.5", "our_plus_s65_a1.0")
    )

    payload = {
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "unique_candidates": len(unique_smiles),
        "fp_failures": fp_failures,
        "pub_invalid_spectra": pub_invalid,
        "ours_invalid_spectra": ours_invalid,
        "wall_seconds": round(time.time() - t_start, 2),
        "criterion_delta_freeze_base": round(best_our_freeze_base - ens_freeze_base, 6),
        "criterion_delta_freeze_s65": round(best_our_freeze_s65 - ens_freeze_s65, 6),
        "passes_criterion_002": bool(
            (best_our_freeze_base - ens_freeze_base >= 0.02) and (best_our_freeze_s65 - ens_freeze_s65 >= 0.02)
        ),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== T-101 COMPARISON TABLE (20,000 val rr_data spectra, seed=42) ===")
    print(f"{'Method':<22} | {'Normal MRR':>10} | {'Top-1':>7} | {'FREEZE(base)':>12} | {'FREEZE(S65)':>11} | {'neg_tr=F':>8} | {'neg_tr=T':>8}")
    print("-" * 94)
    for name, _ in scorers:
        r = results[name]
        n_mrr = r["normal"]["mrr_25"]
        n_t1 = r["normal"]["top1"]
        fb_mrr = r["freeze_base"]["mrr_25"]
        fs_mrr = r["freeze_s65"]["mrr_25"]
        fn_f = r["freeze_base"]["has_val_neg_in_train_false"]["mrr_25"]
        fn_t = r["freeze_base"]["has_val_neg_in_train_true"]["mrr_25"]
        print(f"{name:<22} | {n_mrr:10.6f} | {n_t1:7.4f} | {fb_mrr:12.6f} | {fs_mrr:11.6f} | {fn_f:8.6f} | {fn_t:8.6f}")
    print(f"\nDelta vs ensemble_s65 (FREEZE base): {payload['criterion_delta_freeze_base']:+.6f}")
    print(f"Delta vs ensemble_s65 (FREEZE S65):  {payload['criterion_delta_freeze_s65']:+.6f}")
    print(f"Passes >= +0.02 criterion: {payload['passes_criterion_002']}")
    print(f"Saved report to {OUT_JSON}")


if __name__ == "__main__":
    main()
