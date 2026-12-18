"""CLI entrypoint to estimate runtime and build data/processed/rr_data_v2 (T-103)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from src.rr_data import (
    MAX_WORKERS,
    clamp_workers,
    run_pipeline_v2,
)

TRAIN_PATH = ROOT / "data/raw/train.parquet"
TRAIN_STRUCTS_PATH = ROOT / "data/processed/train_structures.parquet"
CANDIDATE_POOL_PATH = ROOT / "data/processed/candidate_pool.parquet"
PUBCHEM_DIR = ROOT / "data/external/pubchem_own"
MK_CACHE_PATH = ROOT / "data/processed/match_key_cache.parquet"
VALIDATION_QUERIES_PATH = ROOT / "data/processed/validation_queries.parquet"
BENCH_TRUTH_S1 = ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s1.csv"
BENCH_TRUTH_S2 = ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s2.csv"
SEED_FRAG_CACHE_DIR = ROOT / "data/processed/rr_data/fragments_cache"
OUT_DIR = ROOT / "data/processed/rr_data_v2"
PILOT_SPECTRA = 200
FULL_UNIQUE_FORMULAS_EST = 51_181


def load_bench_formulas() -> set[str]:
    t1 = pd.read_csv(BENCH_TRUTH_S1, usecols=["formula"])
    t2 = pd.read_csv(BENCH_TRUTH_S2, usecols=["formula"])
    return set(pd.concat([t1, t2], ignore_index=True)["formula"].astype(str).unique().tolist())


def estimate_full_runtime(out_dir: Path, forced_val_formulas: set[str], workers: int) -> dict:
    """Run a 200-spectrum pilot (1 worker) and extrapolate total duration for workers."""
    pilot_dir = out_dir / "_pilot_200"
    if pilot_dir.exists():
        shutil.rmtree(pilot_dir)

    total_rows = pq.ParquetFile(TRAIN_PATH).metadata.num_rows
    t0 = time.time()
    pilot_report = run_pipeline_v2(
        TRAIN_PATH,
        TRAIN_STRUCTS_PATH,
        CANDIDATE_POOL_PATH,
        PUBCHEM_DIR,
        MK_CACHE_PATH,
        VALIDATION_QUERIES_PATH,
        forced_val_formulas,
        pilot_dir,
        seed_frag_cache_dir=SEED_FRAG_CACHE_DIR,
        workers=1,
        max_rows=PILOT_SPECTRA,
    )
    pilot_wall = time.time() - t0
    shutil.rmtree(pilot_dir, ignore_errors=True)

    counts = pilot_report["counts"]
    timings = pilot_report["timings_seconds"]
    n_kept = max(1, counts["kept_spectra"])
    n_forms = max(1, counts["unique_formulas"])
    n_cands = max(1, counts["unique_candidates"])
    n_val = max(1, counts["n_val_spectra"])
    eff_workers = max(1.0, clamp_workers(workers) * 0.85)

    est_clean = max(timings["clean_spectra"], 15.0) * 1.4
    formula_work = max(0.2, timings["formula_pools"] - 1.5)
    est_formula = 5.0 + formula_work * (FULL_UNIQUE_FORMULAS_EST / n_forms) / eff_workers
    est_unique_cands_full = min(4_200_000, int(n_cands * (FULL_UNIQUE_FORMULAS_EST / n_forms) * 0.65))
    est_frag = 4.0 + timings["fragment_cache"] * (est_unique_cands_full / n_cands) / eff_workers
    est_assemble = 4.0 + timings["assemble_blocks"] * (total_rows / n_kept) / eff_workers
    est_eval = 4.0 + timings["baseline_and_stats"] * ((total_rows * 0.105) / n_val) * 0.35 / eff_workers
    est_total = est_clean + est_formula + est_frag + est_assemble + est_eval

    return {
        "pilot_spectra_requested": PILOT_SPECTRA,
        "pilot_kept_spectra": counts["kept_spectra"],
        "pilot_unique_formulas": counts["unique_formulas"],
        "pilot_unique_candidates": counts["unique_candidates"],
        "pilot_wall_seconds": round(pilot_wall, 2),
        "pilot_timings_seconds": timings,
        "full_dataset_rows": total_rows,
        "extrapolated_seconds": {
            "clean_spectra": round(est_clean, 1),
            "formula_pools": round(est_formula, 1),
            "fragment_cache": round(est_frag, 1),
            "assemble_blocks": round(est_assemble, 1),
            "baseline_and_stats": round(est_eval, 1),
            "total": round(est_total, 1),
            "total_minutes": round(est_total / 60.0, 2),
        },
        "pilot_baseline_val": pilot_report["baseline_val"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free v2 spectrum-fragment dataset (T-103).")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Max CPU workers (capped at 4).")
    parser.add_argument("--estimate-only", action="store_true", help="Only run the 200-spectrum time estimate.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on raw spectra rows.")
    parser.add_argument("--skip-estimate", action="store_true", help="Skip pilot estimate if estimate.json exists.")
    args = parser.parse_args()

    workers = clamp_workers(args.workers)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forced_val_formulas = load_bench_formulas()
    print(f"Loaded {len(forced_val_formulas)} forced T-102 bench formulas for val.", flush=True)

    est_path = OUT_DIR / "estimate_200.json"
    if args.skip_estimate and est_path.exists():
        estimate = json.loads(est_path.read_text(encoding="utf-8"))
    else:
        print(f"Running 200-spectra runtime estimate (workers={workers})...", flush=True)
        estimate = estimate_full_runtime(OUT_DIR, forced_val_formulas, workers=workers)
        est_path.write_text(json.dumps(estimate, indent=2), encoding="utf-8")
        print(json.dumps(estimate, indent=2), flush=True)

    if args.estimate_only:
        return

    print(f"Building full RR v2 dataset (workers={workers}, max_rows={args.max_rows})...", flush=True)
    report = run_pipeline_v2(
        TRAIN_PATH,
        TRAIN_STRUCTS_PATH,
        CANDIDATE_POOL_PATH,
        PUBCHEM_DIR,
        MK_CACHE_PATH,
        VALIDATION_QUERIES_PATH,
        forced_val_formulas,
        OUT_DIR,
        seed_frag_cache_dir=SEED_FRAG_CACHE_DIR,
        workers=workers,
        max_rows=args.max_rows,
    )
    report["estimate_200_spectra"] = estimate

    report_path = OUT_DIR / "rr_data_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(OUT_DIR / "_clean_tmp", ignore_errors=True)
    shutil.rmtree(OUT_DIR / "formula_pool_parts_v2", ignore_errors=True)
    print(f"Saved report to {report_path}", flush=True)
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "split_verification": report["split_verification"],
                "candidate_source_counts": report["candidate_source_counts"],
                "candidate_sampling_mode_counts": report["candidate_sampling_mode_counts"],
                "baseline_val": {k: v for k, v in report["baseline_val"].items() if k != "by_n_candidates"},
                "timings_seconds": report["timings_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
