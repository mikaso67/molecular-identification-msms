"""T-117 phase 2a: the T-116 out-of-fold candidate lists, extended to 20,000 train structures.

Same rules as phase 1 (scripts/t116_build.py): one structure per formula, no validation structure or formula,
one spectrum per structure, PubChem-tier and natural-product isomers (cap 200, random, truth forced in),
FPNet from the fold-safe model of the structure's fold. The truth keeps no library spectrum.
Built in chunks of 2,000 structures (chunk 0 = phase 1, same seed), resumable, stops under 8 GB free disk.
Outputs data/processed/t117/{queries.parquet, candidates_XX.parquet, summary.json}.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from scripts import t116_build as p1  # noqa: E402
from src import cvjoint_data as cj  # noqa: E402

OUT = ROOT / "data/processed/t117"
N = 20000
CHUNK = 2000
MIN_FREE_GB = 8.0


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def build_lists(tier: cj.Tier, table: dict, sample: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    cands, infos = [], []
    for r in sample.iter_rows(named=True):
        truth = {r["inchikey14"], r["scorer_key"]}
        out, info = cj.isomers(tier, table, r["formula"], r["mono_mass"], truth, rng)
        infos.append(dict(inchikey14=r["inchikey14"], n_cand=len(out), **info))
        cands += [dict(query=r["inchikey14"], **c) for c in out]
    return pl.DataFrame(cands), pl.DataFrame(infos)


def run_chunk(i: int, sample: pl.DataFrame, spec: pl.DataFrame, tier, table, np_keys, bits, device) -> dict:
    secs, t = {}, time.time()
    cands, infos = build_lists(tier, table, sample, cj.SEED + i)
    secs["tier_lists"] = round(time.time() - t, 1)
    t = time.time()
    fps = p1.candidate_fps(cands["smiles"].unique().to_list(), bits)
    secs["candidate_fingerprints"] = round(time.time() - t, 1)
    t = time.time()
    folds = dict(zip(sample["inchikey14"], sample["fold_identity"]))
    sub = spec.filter(pl.col("inchikey14").is_in(sample["inchikey14"].implode()))
    logits = p1.query_logits(sub, folds, device)
    seen = p1.query_logits(sub, folds, device, shift=1)
    secs["fpnet_queries"] = round(time.time() - t, 1)
    t = time.time()
    feats = p1.features(cands, fps, logits, np_keys, len(bits), seen)
    secs["features"] = round(time.time() - t, 1)
    feats.with_columns(pl.lit(i).alias("chunk")).write_parquet(OUT / f"candidates_{i:02d}.parquet")
    infos.with_columns(pl.lit(i).alias("chunk")).write_parquet(OUT / f"infos_{i:02d}.parquet")
    (OUT / f"seconds_{i:02d}.json").write_text(json.dumps(secs))
    return secs


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    structs = pl.read_parquet(p1.EXT / "identity_folds/structures.parquet").unique("inchikey14", keep="first")
    sample = cj.sample_structures(structs, p1.hidden_keys(), N)
    assert sample.height == N and sample["formula"].n_unique() == N
    spec_path = OUT / "spectra.parquet"
    if not spec_path.exists():
        p1.pick_spectra(sample["inchikey14"].to_list()).write_parquet(spec_path)
    spec = pl.read_parquet(spec_path)
    tier = cj.load_tier(str(p1.EXT / "pubchem_tier"))
    table = p1.np_table()
    by_formula, np_keys = cj.table_by_formula(table), set(table["key14"])
    bits = np.load(p1.EXT / "fold_safe_fpnet/fp_bits.npy")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = {}
    for i in range(N // CHUNK):
        if (OUT / f"candidates_{i:02d}.parquet").exists():
            continue
        if free_gb() < MIN_FREE_GB:
            print(f"stop: {free_gb():.1f} GB free before chunk {i}", flush=True)
            break
        part = sample.slice(i * CHUNK, CHUNK)
        log[i] = run_chunk(i, part, spec, tier, by_formula, np_keys, bits, device)
        print(f"chunk {i} {log[i]} free {free_gb():.1f} GB", flush=True)
    infos = pl.concat([pl.read_parquet(p) for p in sorted(OUT.glob("infos_*.parquet"))])
    sample.with_row_index("order").join(infos, on="inchikey14").join(
        spec.select("inchikey14", "adduct", "instrument_type", "precursor_mz"), on="inchikey14", how="left"
    ).write_parquet(OUT / "queries.parquet")
    secs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("seconds_*.json"))}
    summary = dict(structures=infos.height, chunks_this_run=sorted(log), seconds_by_chunk=secs,
                   run_seconds=round(time.time() - t0, 1), free_gb=round(free_gb(), 1))
    (OUT / "build_log.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
