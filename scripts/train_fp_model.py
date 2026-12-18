"""Train spectrum-to-fingerprint MLP model and evaluate on validation sets.

Run from project root:
    python -m scripts.train_fp_model
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.candidates import CandidatePool
from src.fp_model import (
    MODEL_PATH,
    BatchGenerator,
    SpectrumMLP,
    create_train_val_splits,
    evaluate_fp_model,
    extract_metadata_features,
    train_spectrum_model,
)
from src.match_keys import KeyCache
from src.validation import weighted_score

SEED = 42
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-4
TIME_BUDGET_SEC = 7200.0  # 2 hours

PROCESSED = Path("data/processed")
RAW = Path("data/raw")
MODELS = Path("models")


def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== T-005 Spectrum-to-Fingerprint Training (Device: {device}) ===")
    t_start = time.time()

    # 1. Load data
    print("Loading datasets and precomputed arrays...")
    meta = pl.read_parquet(
        RAW / "train.parquet",
        columns=["inchikey14", "adduct", "precursor_mz", "ionization_mode", "instrument_type", "collision_energy_ev"],
    )
    queries = pl.read_parquet(PROCESSED / "validation_queries.parquet")
    train_structs = pl.read_parquet(PROCESSED / "train_structures.parquet")
    cache = KeyCache(PROCESSED / "match_key_cache.parquet")
    match_key_of = cache.mapping()

    offsets = np.load(PROCESSED / "peaks_offsets.npy")
    mz = np.load(PROCESSED / "peaks_mz.npy")
    intensity = np.load(PROCESSED / "peaks_intensity.npy")
    train_fps = np.load(PROCESSED / "train_fps.npy")

    # Structure mapping
    ik_to_idx = {ik: idx for idx, ik in enumerate(train_structs["inchikey14"])}
    struct_indices = np.array([ik_to_idx[ik] for ik in meta["inchikey14"]], dtype=np.int32)
    meta_features = extract_metadata_features(meta)

    # 2. Splits (no validation leakage, 2% holdout by structure)
    print("Creating leakage-free train and holdout splits...")
    train_rows, val_rows = create_train_val_splits(meta, queries, match_key_of, holdout_frac=0.02, seed=SEED)
    print(f"Train rows: {len(train_rows):,} | Holdout val rows: {len(val_rows):,}")

    train_gen = BatchGenerator(
        train_rows, struct_indices, offsets, mz, intensity, meta_features, train_fps,
        batch_size=BATCH_SIZE, shuffle=True, seed=SEED,
    )
    val_gen = BatchGenerator(
        val_rows, struct_indices, offsets, mz, intensity, meta_features, train_fps,
        batch_size=BATCH_SIZE, shuffle=False, seed=SEED,
    )

    # 3. Model & Training
    model = SpectrumMLP()
    print("Starting training...")
    history = train_spectrum_model(
        model=model,
        train_gen=train_gen,
        val_gen=val_gen,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        time_budget_sec=TIME_BUDGET_SEC,
        device=device,
        save_path=MODEL_PATH,
    )

    MODELS.mkdir(parents=True, exist_ok=True)
    with open(MODELS / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    train_duration = time.time() - t_start
    print(f"Training completed in {train_duration:.1f}s ({train_duration / 60:.1f} min)")

    # 4. Evaluation
    print("\nLoading pool and precomputed pool fingerprints for evaluation...")
    pool = CandidatePool(pl.read_parquet(PROCESSED / "candidate_pool.parquet"), key_cache=cache)
    pool_fps = np.load(PROCESSED / "pool_fps.npy")

    eval_results = {}
    for scoring in ["soft_tanimoto", "bernoulli"]:
        t0 = time.time()
        print(f"\nEvaluating with scoring: {scoring}...")
        res = evaluate_fp_model(
            model=model,
            pool=pool,
            pool_fps=pool_fps,
            queries=queries,
            meta=meta,
            structures=train_structs,
            offsets=offsets,
            mz=mz,
            intensity=intensity,
            meta_features=meta_features,
            scoring=scoring,
            k=25,
            device=device,
        )
        elapsed = time.time() - t0
        eval_results[scoring] = res

        np_mrr = res["np"]["mrr"]
        ctrl_mrr = res["control"]["mrr"]
        exp_score = weighted_score({"class1": np_mrr, "class2": np_mrr})
        print(f"[{scoring}] np class 2 MRR: {np_mrr:.4f} (top1: {res['np']['top1']:.4f}, hit@25: {res['np']['hit_at_25']:.4f})")
        print(f"[{scoring}] control class 2 MRR: {ctrl_mrr:.4f} (top1: {res['control']['top1']:.4f}, hit@25: {res['control']['hit_at_25']:.4f})")
        print(f"[{scoring}] expected test MRR: {exp_score:.4f} (evaluation took {elapsed:.1f}s)")

    with open(MODELS / "evaluation_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    total_elapsed = time.time() - t_start
    print(f"\n=== All done in {total_elapsed / 60:.1f} min ===")


if __name__ == "__main__":
    main()
