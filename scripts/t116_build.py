"""T-116 phase 1: candidate lists and out-of-fold public features for 2,000 train structures.

One structure per formula (no formula of a validation structure), one spectrum per structure.
Candidates: PubChem-tier isomers of the formula plus the natural-product table of the CV-JOINT cell
(cap 200, random, truth forced in if present).
Features: CV-JOINT features without RT, FPNet from the fold-safe model of the structure's fold.
Outputs data/processed/t116/{queries,candidates}.parquet and summary.json. No training.
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src import cvjoint_data as cj  # noqa: E402
from src.validation import hidden_structures  # noqa: E402

EXT = ROOT / "data/external"
OUT = ROOT / "data/processed/t116"
N = 2000
SPEC_COLS = ["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode",
             "instrument_type", "collision_energy_ev"]
_BITS = None


def hidden_keys() -> set[str]:
    q = pl.read_parquet(ROOT / "data/processed/validation_queries.parquet")
    mk = pl.read_parquet(ROOT / "data/processed/match_key_cache.parquet")
    return set(hidden_structures(q["molecule_id"].unique(), dict(zip(mk["inchikey14"], mk["match_key"]))))


def pick_spectra(keys: list[str], seed: int = cj.SEED) -> pl.DataFrame:
    """One random spectrum per structure, read row group by row group."""
    pf = pq.ParquetFile(ROOT / "data/raw/train.parquet")
    ik = pl.from_arrow(pf.read(columns=["inchikey14"])).with_row_index("row")
    rows = ik.filter(pl.col("inchikey14").is_in(keys))
    rng = np.random.default_rng(seed)
    rows = rows.with_columns(pl.Series("r", rng.random(rows.height))).sort("r").unique("inchikey14", keep="first")
    want = set(rows["row"].to_list())
    parts, start = [], 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        local = [r - start for r in range(start, start + n) if r in want]
        if local:
            parts.append(pl.from_arrow(pf.read_row_group(g, columns=SPEC_COLS).take(local)))
        start += n
    return pl.concat(parts)


def build_lists(tier: cj.Tier, table: dict, sample: pl.DataFrame) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(cj.SEED)
    cands, infos = [], []
    for r in sample.iter_rows(named=True):
        truth = {r["inchikey14"], r["scorer_key"]}
        out, info = cj.isomers(tier, table, r["formula"], r["mono_mass"], truth, rng)
        infos.append(dict(inchikey14=r["inchikey14"], n_cand=len(out), **info))
        cands += [dict(query=r["inchikey14"], **c) for c in out]
    return cands, infos


def _init(code_dir: str, bits: np.ndarray):
    global _BITS
    _BITS = bits
    cj.load_casmi(code_dir)


def _bits(smiles: str):
    from casmi import chem
    b = cj.candidate_bits(chem, _BITS, smiles)
    return None if b is None else np.packbits(b.astype(np.uint8))


def candidate_fps(smiles: list[str], bits: np.ndarray) -> dict[str, np.ndarray | None]:
    code = str(EXT / "v3_code")
    with Pool(10, initializer=_init, initargs=(code, bits)) as pool:
        return dict(zip(smiles, pool.map(_bits, smiles, chunksize=256)))


def query_logits(spec: pl.DataFrame, folds: dict[str, int], device: str, shift: int = 0) -> dict[str, np.ndarray]:
    """Logits by model (fold + shift) % 5: shift 0 never saw the structure, any other shift did (control)."""
    chem, fpnet = cj.load_casmi(str(EXT / "v3_code"))
    out = {}
    for k in range(5):
        sub = [r for r in spec.iter_rows(named=True) if (folds[r["inchikey14"]] + shift) % 5 == k]
        if not sub:
            continue
        model = cj.load_fpnet(fpnet, str(EXT / f"fold_safe_fpnet/fpnet_fold{k}.pt"), device)
        items = [cj.spectrum_item(chem, fpnet, r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], r["adduct"],
                                  r["collision_energy_ev"], r["ionization_mode"]) for r in sub]
        z = cj.fpnet_logits(fpnet, model, items, device)
        out.update({r["inchikey14"]: z[i] for i, r in enumerate(sub)})
        del model
    return out


def features(cands: pl.DataFrame, fps: dict, logits: dict, np_keys: set[str], nbits: int, seen: dict) -> pl.DataFrame:
    parts = []
    for (q,), g in cands.group_by(["query"], maintain_order=True):
        g = g.filter(pl.col("smiles").map_elements(lambda s: fps.get(s) is not None, return_dtype=pl.Boolean))
        if g.height < 2 or q not in logits:
            continue
        cfp = np.unpackbits(np.stack([fps[s] for s in g["smiles"]]), axis=1)[:, :nbits].astype(np.float32)
        fz = cfp @ logits[q].astype(np.float32)
        fz_seen = cfp @ seen[q].astype(np.float32)
        in_np = np.array([k in np_keys for k in g["key14"]])
        f = cj.joint_features(fz, g["pop"].to_numpy(), g["np_bits"].to_numpy(), g["kind"].to_numpy(), in_np)
        extra = [pl.Series("fz", fz), pl.Series("lfz_rank_seen", np.log(cj.rank_desc(fz_seen)))]
        parts.append(g.with_columns(extra + [pl.Series(k, v) for k, v in f.items()]))
    return pl.concat(parts)


def np_table() -> pl.DataFrame:
    return pl.read_parquet(EXT / "heliosli_rtnp/npdb_np.parquet")


def mrr25(log_rank: pl.Series, n_lists: int) -> float:
    r = np.rint(np.exp(log_rank.to_numpy()))
    return round(float(np.where(r <= 25, 1 / r, 0).sum() / n_lists), 4)


def summarize(sample: pl.DataFrame, infos: pl.DataFrame, feats: pl.DataFrame, secs: dict) -> dict:
    lo, hi = cj.TIER_MASS_RANGE
    in_range = sample.filter(pl.col("mono_mass").is_between(lo, hi))["inchikey14"]
    inr = infos.filter(pl.col("inchikey14").is_in(in_range.implode()))
    truth_rows = feats.filter(pl.col("is_truth"))
    sizes = feats.group_by("query").len()["len"]
    return dict(
        structures=sample.height, in_tier_mass_range=inr.height,
        truth_in_tier_pct=round(100 * infos["truth_in_tier"].mean(), 2),
        truth_in_tier_pct_mass_range=round(100 * inr["truth_in_tier"].mean(), 2),
        truth_in_table_only_pct=round(100 * infos["truth_in_table"].mean(), 2),
        truth_in_list_pct=round(100 * infos["truth_in_list"].mean(), 2),
        lists_with_features=int(feats["query"].n_unique()),
        median_list_size=float(sizes.median()), mean_list_size=round(float(sizes.mean()), 1),
        table_rows_pct=round(100 * float((feats["kind"] == -1).mean()), 2),
        capped_lists=int((sizes >= cj.CAP).sum()), singleton_or_empty=int((infos["n_cand"] < 2).sum()),
        median_window_keys=float(infos["window_keys"].median()),
        truth_fz_rank1_pct=round(100 * float((truth_rows["lfz_rank"] == 0).mean()), 2),
        truth_chan_rank1_pct=round(100 * float((truth_rows["lchan_rank"] == 0).mean()), 2),
        mrr25_fz=mrr25(truth_rows["lfz_rank"], feats["query"].n_unique()),
        mrr25_fz_seen_model=mrr25(truth_rows["lfz_rank_seen"], feats["query"].n_unique()),
        mrr25_chan=mrr25(truth_rows["lchan_rank"], feats["query"].n_unique()),
        features_computed=cj.COMPUTABLE, features_missing=cj.RT_FEATURES,
        constant_features=[f for f in cj.COMPUTABLE if feats[f].n_unique() == 1],
        seconds=secs,
    )


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    secs, t0 = {}, time.time()
    structs = pl.read_parquet(EXT / "identity_folds/structures.parquet").unique("inchikey14", keep="first")
    sample = cj.sample_structures(structs, hidden_keys(), N)
    spec = pick_spectra(sample["inchikey14"].to_list())
    secs["sample_and_spectra"] = round(time.time() - t0, 1)
    t = time.time()
    tier = cj.load_tier(str(EXT / "pubchem_tier"))
    table = np_table()
    cands, infos = build_lists(tier, cj.table_by_formula(table), sample)
    cands, infos = pl.DataFrame(cands), pl.DataFrame(infos)
    secs["tier_lists"] = round(time.time() - t, 1)
    t = time.time()
    bits = np.load(EXT / "fold_safe_fpnet/fp_bits.npy")
    fps = candidate_fps(cands["smiles"].unique().to_list(), bits)
    secs["candidate_fingerprints"] = round(time.time() - t, 1)
    t = time.time()
    folds = dict(zip(sample["inchikey14"], sample["fold_identity"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits = query_logits(spec, folds, device)
    seen = query_logits(spec, folds, device, shift=1)
    secs["fpnet_queries"] = round(time.time() - t, 1)
    t = time.time()
    feats = features(cands, fps, logits, set(table["key14"]), len(bits), seen)
    secs["features"] = round(time.time() - t, 1)
    secs["total"] = round(time.time() - t0, 1)
    sample.join(infos, on="inchikey14").join(spec.select("inchikey14", "adduct", "instrument_type", "precursor_mz"),
                                             on="inchikey14", how="left").write_parquet(OUT / "queries.parquet")
    feats.write_parquet(OUT / "candidates.parquet")
    summary = summarize(sample, infos, feats, secs)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
