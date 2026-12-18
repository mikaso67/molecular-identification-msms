"""T-102 Step 2: build the 2,000-spectrum unseen-formula S65 benchmark dataset and 2 parallel Kaggle harness kernels.

Selects 2,000 clean spectra (up to 4 per molecule, seed 42) from rr_data val whose molecular formula never
appears in rr_data train, creates 2 balanced shards (~306 molecules / ~1,000 spectra each), publishes
mikaso67/msms-t102-bench-data (private), and builds private GPU harness kernels msms-t102-bench-s1 and s2
running unmodified S65 under condition c2t + our corrected overlay for alpha in (0.25, 0.5, 1.0).
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_s75  # noqa: E402
from src import harness_data as hd  # noqa: E402
from src import harness_shim  # noqa: E402
from src import np_rule  # noqa: E402
from src.metric import structure_key  # noqa: E402

TOKEN_FILE = Path.home() / ".kaggle" / "access_token.txt"
if TOKEN_FILE.is_file():
    os.environ["KAGGLE_USERNAME"] = "mikaso67"
    os.environ["KAGGLE_KEY"] = TOKEN_FILE.read_text(encoding="utf-8").strip()

SEED = 42
TARGET_SPECTRA = 2000
MAX_SPECTRA_PER_MOL = 4
MASS_RANGE = (100.0, 1500.0)
CLEAN_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-")

TRAIN_PARQUET = ROOT / "data/raw/train.parquet"
TEST_PARQUET = ROOT / "data/raw/test.parquet"
COCONUT_CSV = ROOT / "data/external/coconut/coconut_csv_lite-10-2026.csv"
PUBCHEM_DIR = ROOT / "data/external/pubchem_own"
MK_CACHE = ROOT / "data/processed/match_key_cache.parquet"
RR_TRAIN_DIR = ROOT / "data/processed/rr_data/train"
RR_VAL_DIR = ROOT / "data/processed/rr_data/val"
S65_DIR = ROOT / "kaggle/community/msms-s65-copy-0484"

DATA_SLUG = "msms-t102-bench-data"
DATA_ID = f"mikaso67/{DATA_SLUG}"
DS_DIR = ROOT / "kaggle/datasets" / DATA_SLUG
BENCH_OUT_DIR = ROOT / "data/processed/t102_bench"


def _tautomer_ik14s(smiles: str, max_taut: int = 200) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    found = {Chem.MolToInchiKey(mol)[:14]}
    try:
        enum = rdMolStandardize.TautomerEnumerator()
        enum.SetMaxTautomers(max_taut)
        enum.SetMaxTransforms(max_taut)
        found.update(Chem.MolToInchiKey(t)[:14] for t in enum.Enumerate(mol))
    except Exception:
        pass
    return sorted(found)


def _rounded(mz: pd.Series) -> pd.Series:
    return (mz * 100.0 - np.round(mz * 100.0)).abs() < 1e-6


def select_benchmark_spectra() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select 2,000 clean unseen-formula spectra from rr_data val (seed 42, cap 4 per molecule)."""
    tr_forms = set(
        pl.concat([pl.read_parquet(p, columns=["formula"]) for p in sorted(RR_TRAIN_DIR.glob("part_*.parquet"))])["formula"]
        .unique()
        .to_list()
    )
    val_df = pl.concat(
        [
            pl.read_parquet(
                p,
                columns=["spectrum_id", "formula", "truth_inchikey14", "truth_smiles", "polarity", "precursor_mz", "adduct"],
            )
            for p in sorted(RR_VAL_DIR.glob("part_*.parquet"))
        ]
    )
    unseen = val_df.filter(~pl.col("formula").is_in(list(tr_forms)))
    sids = unseen["spectrum_id"].to_numpy()

    raw = pl.read_parquet(
        TRAIN_PARQUET,
        columns=["ingest_lib", "inchikey14", "adduct", "precursor_mz", "precursor_error_ppm", "instrument_type"],
    )[sids]

    df = unseen.with_columns(
        [
            raw["ingest_lib"].alias("ingest_lib"),
            raw["precursor_error_ppm"].alias("ppm"),
            raw["instrument_type"].alias("instrument_type"),
            raw["inchikey14"].alias("raw_ik14"),
        ]
    ).to_pandas()

    clean_df = df[
        df["adduct"].isin(CLEAN_ADDUCTS) & (df["ppm"].abs() <= 10.0) & (~_rounded(df["precursor_mz"]))
    ].copy()

    uniq = clean_df.drop_duplicates("truth_inchikey14").copy()
    masses = []
    for smi in uniq["truth_smiles"]:
        m = Chem.MolFromSmiles(smi)
        masses.append(Descriptors.ExactMolWt(m) if m is not None else np.nan)
    uniq["exact_mass"] = masses

    coco_df = pd.read_csv(COCONUT_CSV, usecols=["standard_inchi_key", "exact_molecular_weight"])
    coco_m = np.sort(coco_df["exact_molecular_weight"].dropna().to_numpy(dtype=np.float64))
    coco_raw_iks = set(coco_df["standard_inchi_key"].dropna().astype(str).str[:14])

    mk = pd.read_parquet(MK_CACHE, columns=["inchikey14", "match_key"])
    mk_map = dict(zip(mk["inchikey14"].astype(str), mk["match_key"].astype(str)))
    coco_canon_iks = {mk_map.get(k, k) for k in coco_raw_iks}

    uniq["has_coco_30"] = [
        bool(
            np.isfinite(m)
            and (np.searchsorted(coco_m, m * (1 + 30e-6), "right") > np.searchsorted(coco_m, m * (1 - 30e-6), "left"))
        )
        for m in uniq["exact_mass"]
    ]
    uniq["in_coconut"] = uniq["truth_inchikey14"].isin(coco_canon_iks) | uniq["raw_ik14"].isin(coco_raw_iks)

    pc_idx = np_rule.PubchemIndex(PUBCHEM_DIR)
    uniq["pc_hits"] = [
        int(np.searchsorted(pc_idx.mass, m * (1 + 10e-6), "right") - np.searchsorted(pc_idx.mass, m * (1 - 10e-6), "left"))
        if np.isfinite(m)
        else 0
        for m in uniq["exact_mass"]
    ]
    uniq["in_pubchem"] = [
        bool(pc_idx.contains(float(m), [ik, rik])) if np.isfinite(m) else False
        for m, ik, rik in zip(uniq["exact_mass"], uniq["truth_inchikey14"], uniq["raw_ik14"])
    ]

    elig_uniq = uniq[
        uniq["has_coco_30"]
        & (uniq["pc_hits"] >= 1)
        & uniq["exact_mass"].between(*MASS_RANGE)
    ].copy()
    eligible_truths = set(elig_uniq["truth_inchikey14"])
    elig_df = clean_df[clean_df["truth_inchikey14"].isin(eligible_truths)].copy()

    rng = np.random.default_rng(SEED)
    mol_keys = sorted(eligible_truths)
    rng.shuffle(mol_keys)
    by_mol = {k: g.sort_values("spectrum_id") for k, g in elig_df.groupby("truth_inchikey14", sort=False)}

    picked_parts = []
    total_sp = 0
    for k in mol_keys:
        g = by_mol[k]
        take_n = min(len(g), MAX_SPECTRA_PER_MOL, TARGET_SPECTRA - total_sp)
        if take_n <= 0:
            break
        if take_n < len(g):
            idxs = np.sort(rng.choice(len(g), size=take_n, replace=False))
            sub = g.iloc[idxs]
        else:
            sub = g
        picked_parts.append(sub)
        total_sp += len(sub)
        if total_sp >= TARGET_SPECTRA:
            break

    picked = pd.concat(picked_parts, ignore_index=True)
    assert len(picked) == TARGET_SPECTRA, f"Expected {TARGET_SPECTRA} spectra, got {len(picked)}"
    chosen_meta = elig_uniq[elig_uniq["truth_inchikey14"].isin(set(picked["truth_inchikey14"]))].copy()
    return picked, chosen_meta


def _upload_benchmark_dataset(notes: str) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    exists = False
    try:
        st = str(api.dataset_status(DATA_ID)).lower()
        exists = st in {"ready", "pending"}
    except Exception:
        exists = False
    if exists:
        api.dataset_create_version(
            folder=str(DS_DIR),
            version_notes=notes,
            quiet=False,
            convert_to_csv=False,
            delete_old_versions=False,
            dir_mode="zip",
        )
    else:
        api.dataset_create_new(
            folder=str(DS_DIR),
            public=False,
            quiet=False,
            convert_to_csv=False,
            dir_mode="zip",
        )
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            st = str(api.dataset_status(DATA_ID)).lower()
        except Exception as exc:
            print(f"  status({DATA_ID}) polling transiently failed: {exc}", flush=True)
            time.sleep(5)
            continue
        print(f"  status({DATA_ID}) = {st}", flush=True)
        if st == "ready":
            break
        if st == "error":
            raise RuntimeError(f"Dataset {DATA_ID} failed")
        time.sleep(5)
    time.sleep(5)


def _expand_remove_ik14(mkeys: list[str], smiles_list: list[str], existing: list[str] | None = None) -> list[str]:
    mk = pd.read_parquet(MK_CACHE, columns=["inchikey14", "match_key"])
    mk_map = dict(zip(mk["inchikey14"].astype(str), mk["match_key"].astype(str)))
    tr_raw_iks = pl.read_parquet(TRAIN_PARQUET, columns=["inchikey14"])["inchikey14"].unique().to_list()
    by_mk: dict[str, set[str]] = {}
    for rik in tr_raw_iks:
        by_mk.setdefault(mk_map.get(rik, rik), set()).add(rik)
    remove_set: set[str] = set(existing or []) | set(mkeys)
    for mkey, smi in zip(mkeys, smiles_list):
        remove_set.update(by_mk.get(mkey, set()))
        remove_set.update(_tautomer_ik14s(smi))
        sk = structure_key(smi)
        if sk:
            remove_set.add(sk)
    return sorted(remove_set)


def _load_clean_unseen_val() -> pd.DataFrame:
    tr_forms = set(
        pl.concat([pl.read_parquet(p, columns=["formula"]) for p in sorted(RR_TRAIN_DIR.glob("part_*.parquet"))])["formula"]
        .unique()
        .to_list()
    )
    val_df = pl.concat(
        [
            pl.read_parquet(
                p,
                columns=["spectrum_id", "formula", "truth_inchikey14", "truth_smiles", "polarity", "precursor_mz", "adduct"],
            )
            for p in sorted(RR_VAL_DIR.glob("part_*.parquet"))
        ]
    )
    unseen = val_df.filter(~pl.col("formula").is_in(list(tr_forms)))
    sids = unseen["spectrum_id"].to_numpy()
    raw = pl.read_parquet(
        TRAIN_PARQUET,
        columns=["ingest_lib", "inchikey14", "adduct", "precursor_mz", "precursor_error_ppm", "ionization_mode", "instrument_type"],
    )[sids]
    df = unseen.with_columns(
        [
            raw["ingest_lib"].alias("ingest_lib"),
            raw["precursor_error_ppm"].alias("ppm"),
            raw["ionization_mode"].alias("pol_raw"),
            raw["instrument_type"].alias("instrument_type"),
            raw["inchikey14"].alias("raw_ik14"),
        ]
    ).to_pandas()
    pos_add = df["adduct"].str.endswith("+")
    neg_add = df["adduct"].str.endswith("-")
    pos_pol = df["pol_raw"] == "positive"
    return df[
        df["adduct"].isin(CLEAN_ADDUCTS)
        & (df["ppm"].abs() <= 10.0)
        & (~_rounded(df["precursor_mz"]))
        & (~((pos_add & ~pos_pol) | (neg_add & pos_pol)))
    ].copy()


def repair_s2_benchmark_dataset(bad_mid: str = "m_e00023", skip_upload: bool = False) -> dict:
    """Replace a single failed molecule in shard s2 without modifying completed shard s1."""
    truth_s1 = pd.read_csv(DS_DIR / "truth_s1.csv")
    truth_s2 = pd.read_csv(DS_DIR / "truth_s2.csv")
    fake_s1 = pd.read_parquet(DS_DIR / "fake_test_s1.parquet")
    fake_s2 = pd.read_parquet(DS_DIR / "fake_test_s2.parquet")
    selection = json.loads((DS_DIR / "selection.json").read_text(encoding="utf-8"))

    bad_rows = truth_s2[truth_s2["molecule_id"] == bad_mid]
    assert len(bad_rows) == 1, f"{bad_mid} not found in truth_s2.csv"
    bad_key = str(bad_rows["match_key"].iloc[0])
    need_spectra = int(bad_rows["n_query_spectra"].iloc[0])
    used_keys = set(truth_s1["match_key"].astype(str)) | set(truth_s2["match_key"].astype(str))

    clean_df = _load_clean_unseen_val()
    clean_df = clean_df[~clean_df["truth_inchikey14"].isin(used_keys)].copy()
    vc = clean_df["truth_inchikey14"].value_counts()
    cand_keys = sorted(vc[vc >= need_spectra].index)

    pm_path = ROOT / "data/processed/t087/pool_meta.parquet"
    pm = pd.read_parquet(pm_path, columns=["key", "src", "mass"])
    pm_coco_m = np.sort(pm.loc[pm["src"] == 2, "mass"].to_numpy(dtype=np.float64))
    coco_df = pd.read_csv(COCONUT_CSV, usecols=["standard_inchi_key"])
    coco_raw_iks = set(coco_df["standard_inchi_key"].dropna().astype(str).str[:14])
    mk = pd.read_parquet(MK_CACHE, columns=["inchikey14", "match_key"])
    mk_map = dict(zip(mk["inchikey14"].astype(str), mk["match_key"].astype(str)))
    coco_canon_iks = {mk_map.get(k, k) for k in coco_raw_iks}
    pc_idx = np_rule.PubchemIndex(PUBCHEM_DIR)

    rng = np.random.default_rng(SEED)
    rng.shuffle(cand_keys)
    rep_key = rep_sub = rep_mass = None
    for k in cand_keys:
        sub = clean_df[clean_df["truth_inchikey14"] == k].sort_values("spectrum_id")
        mol = Chem.MolFromSmiles(str(sub["truth_smiles"].iloc[0]))
        if mol is None:
            continue
        m = float(Descriptors.ExactMolWt(mol))
        if not (250.0 <= m <= 750.0):
            continue
        coco_hits = int(np.searchsorted(pm_coco_m, m * (1 + 10e-6), "right") - np.searchsorted(pm_coco_m, m * (1 - 10e-6), "left"))
        pc_hits = int(np.searchsorted(pc_idx.mass, m * (1 + 10e-6), "right") - np.searchsorted(pc_idx.mass, m * (1 - 10e-6), "left"))
        if coco_hits >= 10 and pc_hits >= 10 and pc_idx.contains(m, [k]):
            idxs = np.sort(rng.choice(len(sub), size=need_spectra, replace=False)) if len(sub) > need_spectra else np.arange(len(sub))
            rep_key = k
            rep_sub = sub.iloc[idxs].copy()
            rep_mass = m
            break
    assert rep_key is not None, "No eligible replacement molecule found"

    used_mids = set(truth_s1["molecule_id"].astype(str)) | set(truth_s2["molecule_id"].astype(str))
    used_sids = set(fake_s1["spectrum_id"].astype(str)) | set(fake_s2["spectrum_id"].astype(str))
    rep_mid = [m for m in hd.new_ids(len(used_mids) + 50, "m", seed=SEED) if m not in used_mids][0]
    rep_sids = [s for s in hd.new_ids(len(used_sids) + 200, "s", seed=SEED + 1) if s not in used_sids][:need_spectra]

    test_schema = pq.read_schema(TEST_PARQUET)
    cols = [name for name in test_schema.names]
    raw_rep = pl.read_parquet(
        TRAIN_PARQUET,
        columns=[c for c in cols if c not in ("molecule_id", "spectrum_id")] + ["inchikey14"],
    )[rep_sub["spectrum_id"].to_numpy(dtype=np.int64)].to_pandas()
    raw_rep["molecule_id"] = rep_mid
    raw_rep["spectrum_id"] = rep_sids
    rep_iks = sorted(set(raw_rep["inchikey14"].astype(str)))

    fake_s2_kept = fake_s2[fake_s2["molecule_id"] != bad_mid].copy()
    fake_s2_new = pd.concat([fake_s2_kept, raw_rep[cols]], ignore_index=True).sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(fake_s2_new[cols], schema=test_schema, preserve_index=False), DS_DIR / "fake_test_s2.parquet")

    in_coco = rep_key in coco_canon_iks or any(r in coco_raw_iks for r in rep_iks)
    in_pc = bool(pc_idx.contains(rep_mass, [rep_key] + rep_iks))
    rep_truth = {
        "molecule_id": rep_mid,
        "match_key": rep_key,
        "smiles": str(rep_sub["truth_smiles"].iloc[0]),
        "formula": str(rep_sub["formula"].iloc[0]),
        "exact_mass": rep_mass,
        "n_query_spectra": need_spectra,
        "in_coconut": bool(in_coco),
        "in_pubchem": bool(in_pc),
        "group": "coconut" if in_coco else "other",
    }
    truth_s2_new = pd.concat([truth_s2[truth_s2["molecule_id"] != bad_mid], pd.DataFrame([rep_truth])], ignore_index=True).sort_values("molecule_id").reset_index(drop=True)
    truth_s2_new.to_csv(DS_DIR / "truth_s2.csv", index=False)
    hd.placeholder_sample(truth_s2_new["molecule_id"].tolist()).to_csv(DS_DIR / "fake_sample_submission_s2.csv", index=False)

    remove_ik14 = _expand_remove_ik14([rep_key], [rep_truth["smiles"]], existing=list(selection["remove_ik14"]) + rep_iks)
    selection["remove_ik14"] = remove_ik14
    selection["remove_keys"] = remove_ik14
    selection["unique_formulas"] = int(pd.concat([truth_s1, truth_s2_new], ignore_index=True)["formula"].nunique())
    selection["repaired_s2"] = {"replaced_mid": bad_mid, "replaced_key": bad_key, "with_mid": rep_mid, "with_key": rep_key}
    selection["shards"]["s2"] = {
        "molecules": len(truth_s2_new),
        "spectra": len(fake_s2_new),
        "in_coconut": int(truth_s2_new["in_coconut"].sum()),
        "in_pubchem": int(truth_s2_new["in_pubchem"].sum()),
    }
    (DS_DIR / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    (BENCH_OUT_DIR / "bench_selection_summary.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    if not skip_upload:
        _upload_benchmark_dataset("T-102 repair s2 single uncovered high-mass molecule (s1 unchanged)")
    return selection


def build_benchmark_dataset(skip_upload: bool = False) -> dict:
    """Build fake_test_s{1,2}.parquet, truth_s{1,2}.csv, selection.json, and upload to Kaggle."""
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    picked, chosen_meta = select_benchmark_spectra()

    # Load full raw spectra for the 2,000 selected spectrum_ids
    picked_sids = picked["spectrum_id"].to_numpy(dtype=np.int64)
    raw_full = pl.read_parquet(
        TRAIN_PARQUET,
        columns=[
            "inchikey14",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "base_peak_intensity",
            "adduct",
            "ionization_mode",
            "instrument_type",
            "precursor_mz",
            "collision_energy_orig",
            "collision_energy_ev",
            "collision_energy_orig_units",
        ],
    )[picked_sids].to_pandas()
    raw_full["match_key"] = picked["truth_inchikey14"].to_numpy()
    raw_full["formula"] = picked["formula"].to_numpy()

    # Verify alignment
    assert np.allclose(raw_full["precursor_mz"].to_numpy(), picked["precursor_mz"].to_numpy())
    assert list(raw_full["adduct"]) == list(picked["adduct"])

    # Compute exhaustive remove_ik14 (every raw inchikey14 in train.parquet sharing match_key + tautomers)
    mk = pd.read_parquet(MK_CACHE, columns=["inchikey14", "match_key"])
    mk_map = dict(zip(mk["inchikey14"].astype(str), mk["match_key"].astype(str)))
    tr_raw_iks = pl.read_parquet(TRAIN_PARQUET, columns=["inchikey14"])["inchikey14"].unique().to_list()
    by_mk: dict[str, set[str]] = {}
    for rik in tr_raw_iks:
        by_mk.setdefault(mk_map.get(rik, rik), set()).add(rik)

    chosen_keys = sorted(chosen_meta["truth_inchikey14"].unique())
    remove_set: set[str] = set(chosen_keys) | set(raw_full["inchikey14"].astype(str))
    for row in chosen_meta.itertuples():
        mkey = str(row.truth_inchikey14)
        remove_set.update(by_mk.get(mkey, set()))
        remove_set.update(_tautomer_ik14s(str(row.truth_smiles)))
        # Ensure exact structure_key consistency too
        sk = structure_key(str(row.truth_smiles))
        if sk:
            remove_set.add(sk)
    remove_ik14 = sorted(remove_set)

    # Assign molecule_ids and split into 2 balanced shards by spectrum count
    mol_ids = hd.new_ids(len(chosen_keys), "m", seed=SEED)
    key_to_mid = dict(zip(chosen_keys, mol_ids))
    spec_counts = raw_full.groupby("match_key").size().to_dict()

    mol_rows = []
    for row in chosen_meta.itertuples():
        mkey = str(row.truth_inchikey14)
        mid = key_to_mid[mkey]
        mol_rows.append(
            {
                "molecule_id": mid,
                "match_key": mkey,
                "smiles": str(row.truth_smiles),
                "formula": str(row.formula),
                "exact_mass": float(row.exact_mass),
                "n_query_spectra": int(spec_counts[mkey]),
                "in_coconut": bool(row.in_coconut),
                "in_pubchem": bool(row.in_pubchem),
                "group": "coconut" if bool(row.in_coconut) else "other",
            }
        )
    truth_all = pd.DataFrame(mol_rows).sort_values(["n_query_spectra", "molecule_id"], ascending=[False, True]).reset_index(drop=True)
    truth_s1 = truth_all.iloc[0::2].sort_values("molecule_id").reset_index(drop=True)
    truth_s2 = truth_all.iloc[1::2].sort_values("molecule_id").reset_index(drop=True)

    sids_all = hd.new_ids(len(raw_full), "s", seed=SEED + 1)
    raw_full["molecule_id"] = raw_full["match_key"].map(key_to_mid)
    raw_full["spectrum_id"] = sids_all
    test_schema = pq.read_schema(TEST_PARQUET)
    cols = [name for name in test_schema.names]

    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    DS_DIR.mkdir(parents=True, exist_ok=True)

    shard_stats = {}
    for shard, tr_df in [("s1", truth_s1), ("s2", truth_s2)]:
        mset = set(tr_df["molecule_id"])
        sub_q = raw_full[raw_full["molecule_id"].isin(mset)].sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)
        table = pa.Table.from_pandas(sub_q[cols], schema=test_schema, preserve_index=False)
        pq.write_table(table, DS_DIR / f"fake_test_{shard}.parquet")
        sample = hd.placeholder_sample(tr_df["molecule_id"].tolist())
        sample.to_csv(DS_DIR / f"fake_sample_submission_{shard}.csv", index=False)
        tr_df.to_csv(DS_DIR / f"truth_{shard}.csv", index=False)
        shard_stats[shard] = {
            "molecules": len(tr_df),
            "spectra": len(sub_q),
            "in_coconut": int(tr_df["in_coconut"].sum()),
            "in_pubchem": int(tr_df["in_pubchem"].sum()),
        }

    selection = {
        "seed": SEED,
        "total_spectra": len(raw_full),
        "total_molecules": len(truth_all),
        "unique_formulas": int(truth_all["formula"].nunique()),
        "remove_ik14": remove_ik14,
        "remove_keys": remove_ik14,
        "shards": shard_stats,
    }
    (DS_DIR / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    (DS_DIR / "dataset-metadata.json").write_text(
        json.dumps({"title": "msms t102 bench data", "id": DATA_ID, "licenses": [{"name": "CC0-1.0"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (BENCH_OUT_DIR / "bench_selection_summary.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    if not skip_upload:
        _upload_benchmark_dataset("T-102 2000-spectrum unseen-formula benchmark (2 shards)")

    return selection


BENCH_CREDITS = """# T-102 Benchmark Harness (S65 on unseen-formula rr_data val, shard %s)

The cells between setup and scoring are an unmodified copy of `msms-s65-copy-0484` (alexchilton 0.484 + `mikaso67/msms-ours-v2`).
Setup redirects competition files to `mikaso67/msms-t102-bench-data` (`c2t` isolation), and the final cell measures S65 alone
vs S65 + corrected RR overlay for alpha in (0.25, 0.5, 1.0).
"""

BENCH_SETUP_TEMPLATE = r'''# ── T-102 Harness setup (shard __SHARD__, condition c2t) ───────────────────────────────────────────
import glob, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SHARD = '__SHARD__'
HX_T0 = time.time()
HX = Path('/kaggle/working/harness'); HX.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(sorted(glob.glob('/kaggle/input/**/msms-t102-bench-data', recursive=True), key=len)[0])
REAL = Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra')
assert (REAL / 'train.parquet').is_file() and (DATA_DIR / f'fake_test_{SHARD}.parquet').is_file()

SHIM_DIR = HX / 'shim'; SHIM_DIR.mkdir(exist_ok=True)
(SHIM_DIR / 'harness_shim.py').write_text(__SHIM_SOURCE__)
(SHIM_DIR / 'harness_score.py').write_text(__SCORE_SOURCE__)
(SHIM_DIR / 'harness_c2t.py').write_text(__C2T_SOURCE__)
(SHIM_DIR / 'sitecustomize.py').write_text(__SITE_SOURCE__)

selection = json.loads((DATA_DIR / 'selection.json').read_text())
truth = pd.read_csv(DATA_DIR / f'truth_{SHARD}.csv')
SETUP_INFO = {'shard': SHARD, 'condition': 'c2t', 'molecules': int(len(truth))}
redirects = {
    str(REAL / 'test.parquet'): str(DATA_DIR / f'fake_test_{SHARD}.parquet'),
    str(REAL / 'sample_submission.csv'): str(DATA_DIR / f'fake_sample_submission_{SHARD}.csv'),
}

def write_filtered_train(source, target, ik14s):
    wanted = pa.array(sorted(ik14s))
    file = pq.ParquetFile(source)
    removed = total = 0
    with pq.ParquetWriter(target, file.schema_arrow) as writer:
        for group in range(file.num_row_groups):
            table = file.read_row_group(group)
            mask = pc.is_in(table.column('inchikey14'), value_set=wanted)
            removed += int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0)
            total += table.num_rows
            writer.write_table(table.filter(pc.invert(mask)))
    return removed, total

t0 = time.time()
train_filtered = HX / 'train_filtered.parquet'
removed, total = write_filtered_train(REAL / 'train.parquet', train_filtered, selection['remove_ik14'])
redirects[str(REAL / 'train.parquet')] = str(train_filtered)
SETUP_INFO.update(train_rows=total, train_rows_removed=removed, train_filter_seconds=round(time.time() - t0, 1))
assert removed >= 2000, f'Expected >=2000 train rows removed, got {removed}'

sys.path.insert(0, str(SHIM_DIR))
import harness_c2t
t1 = time.time()
pool_files = sorted(glob.glob('/kaggle/input/**/pool_meta.parquet', recursive=True))
popularity_files = sorted(glob.glob('/kaggle/input/**/pool_popularity.csv', recursive=True))
assert pool_files and popularity_files, (pool_files, popularity_files)
pool_meta = pd.read_parquet(pool_files[0])
assert all(pq.ParquetFile(p).metadata.num_rows == len(pool_meta) for p in pool_files), 'pool_meta copies differ'
pool_c2t, c2t = harness_c2t.convert_pool_meta(pool_meta, selection['remove_keys'])
pool_c2t_path = HX / 'pool_meta_c2t.parquet'
pool_c2t.to_parquet(pool_c2t_path)
popularity = pd.read_csv(popularity_files[0])
popularity_c2t, popularity_dropped = harness_c2t.drop_popularity_rows(popularity, c2t['gone'])
popularity_c2t_path = HX / 'pool_popularity_c2t.csv'
popularity_c2t.to_csv(popularity_c2t_path, index=False)
for path in pool_files:
    redirects[path] = str(pool_c2t_path)
for path in popularity_files:
    redirects[path] = str(popularity_c2t_path)
SETUP_INFO['c2t'] = dict(
    pool_rows=len(pool_meta), coconut_rows=c2t['coconut_rows'], removed_rows=c2t['removed_rows'],
    kept_keys=len(c2t['kept']), gone_keys=len(c2t['gone']), popularity_rows=len(popularity),
    popularity_dropped=popularity_dropped, seconds=round(time.time() - t1, 1),
)
assert c2t['coconut_rows'] >= 20 and c2t['removed_rows'] >= 50, SETUP_INFO['c2t']
del pool_meta, pool_c2t, popularity, popularity_c2t

config = dict(
    condition='c2t', redirects=redirects, remove_keys=c2t['hidden_keys'], remove_smiles=[],
    truth_masses=[], truth_match_keys=[], log_path=str(HX / 'hooks.log'),
)
(HX / 'config.json').write_text(json.dumps(config))
os.environ['HARNESS_CONFIG'] = str(HX / 'config.json')
os.environ['PYTHONPATH'] = str(SHIM_DIR) + os.pathsep + os.environ.get('PYTHONPATH', '')
import harness_shim
harness_shim.install(config)
SETUP_INFO['setup_seconds'] = round(time.time() - HX_T0, 1)
(HX / 'setup.json').write_text(json.dumps(SETUP_INFO, indent=1))
print('T102 HARNESS SETUP', json.dumps(SETUP_INFO), flush=True)
'''

BENCH_EVAL_TEMPLATE = r'''# ── T-102 Bench evaluation: S65 alone vs corrected RR overlay (alpha = 0.25, 0.5, 1.0) ─────────────
import collections, json, shutil, subprocess, sys, time, traceback
from pathlib import Path
import pandas as pd

LOGS = ROOT / 'logs'; LOGS.mkdir(exist_ok=True)
shutil.copy2(ROOT / 'submission.csv', ROOT / 'submission_s65.csv')

OVERLAY_CODE_025 = __OVERLAY_025__
OVERLAY_CODE_050 = __OVERLAY_050__
OVERLAY_CODE_100 = __OVERLAY_100__

BENCH_RESULT = {'shard': SHARD, 'setup': SETUP_INFO, 'seconds_s65': round(time.time() - NB_T0, 1)}
BENCH_RESULT['stages'] = [(name, round(sec, 1), status) for name, sec, status in STAGES]

def _score_file(sub_file: Path, tag: str) -> dict:
    out_json = LOGS / f'score_{tag}.json'
    env = {k: v for k, v in os.environ.items() if k != 'HARNESS_CONFIG'}
    done = subprocess.run(
        [sys.executable, str(SHIM_DIR / 'harness_score.py'), str(sub_file), str(DATA_DIR / f'truth_{SHARD}.csv'), str(SHIM_DIR), str(out_json)],
        env=env, capture_output=True, text=True, timeout=1800,
    )
    print(f'[{tag}]', done.stdout.strip(), done.stderr[-400:].strip(), flush=True)
    done.check_returncode()
    return json.loads(out_json.read_text())

BENCH_RESULT['scores'] = {'s65': _score_file(ROOT / 'submission_s65.csv', 's65')}
BENCH_RESULT['audits'] = {}

for tag, code in [('a025', OVERLAY_CODE_025), ('a050', OVERLAY_CODE_050), ('a100', OVERLAY_CODE_100)]:
    shutil.copy2(ROOT / 'submission_s65.csv', ROOT / 'submission.csv')
    if (ROOT / 'rr_maison_audit.json').is_file():
        (ROOT / 'rr_maison_audit.json').unlink()
    ns = {}
    exec(code, ns)
    shutil.copy2(ROOT / 'submission.csv', ROOT / f'submission_{tag}.csv')
    if (ROOT / 'rr_maison_audit.json').is_file():
        audit = json.loads((ROOT / 'rr_maison_audit.json').read_text())
        BENCH_RESULT['audits'][tag] = audit
        (ROOT / f'audit_{tag}.json').write_text(json.dumps(audit, indent=2))
    BENCH_RESULT['scores'][tag] = _score_file(ROOT / f'submission_{tag}.csv', tag)

shutil.copy2(ROOT / 'submission_s65.csv', ROOT / 'submission.csv')

for extra in ('apex_extlib_audit.json', 'v8_report.json', 'merge_report.json'):
    if (ROOT / extra).is_file():
        BENCH_RESULT[extra.replace('.json', '')] = json.loads((ROOT / extra).read_text())

events = [json.loads(line) for line in (HX / 'hooks.log').read_text().splitlines()]
BENCH_RESULT['hook_events'] = dict(collections.Counter(e['event'] for e in events))
BENCH_RESULT['hook_processes'] = sorted({e['proc'] for e in events})
BENCH_RESULT['hook_removed'] = {
    name: sum(x.get('removed', 0) + x.get('hidden', 0) for x in events if x['event'] == name)
    for name in {e['event'] for e in events if e['event'].endswith(('removed', 'hidden'))}
}
shutil.copy(HX / 'hooks.log', LOGS / 'hooks.log')
shutil.copy(HX / 'setup.json', LOGS / 'setup.json')
BENCH_RESULT['seconds_total'] = round(time.time() - NB_T0, 1)
(ROOT / 'bench_summary.json').write_text(json.dumps(BENCH_RESULT, indent=2, default=str))

for heavy in ('harness/train_filtered.parquet', 'harness/pool_meta_c2t.parquet', 'harness/pool_popularity_c2t.csv',
              'work', 'numba_cache', 'p2s_code', 'ice_work', 'gl_work', 'eng', 'ours_bundle', 'rr_bundle'):
    path = ROOT / heavy
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()

print('T102 BENCH COMPLETE', json.dumps(BENCH_RESULT['scores']), flush=True)
'''


def _cell(kind: str, cid: str, src: str) -> dict:
    base = {"cell_type": kind, "id": cid, "metadata": {}, "source": src.splitlines(keepends=True)}
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


def build_harness_kernel(shard: str) -> Path:
    slug = f"msms-t102-bench-{shard}"
    nb = json.loads((S65_DIR / "msms-s65-copy-0484.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((S65_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    shim_src = (ROOT / "src/harness_shim.py").read_text(encoding="utf-8")
    score_src = (ROOT / "src/harness_score.py").read_text(encoding="utf-8")
    c2t_src = (ROOT / "src/harness_c2t.py").read_text(encoding="utf-8")

    setup_src = (
        BENCH_SETUP_TEMPLATE
        .replace("__SHARD__", shard)
        .replace("__SHIM_SOURCE__", repr(shim_src))
        .replace("__SCORE_SOURCE__", repr(score_src))
        .replace("__C2T_SOURCE__", repr(c2t_src))
        .replace("__SITE_SOURCE__", repr(harness_shim.SITECUSTOMIZE))
    )
    eval_src = (
        BENCH_EVAL_TEMPLATE
        .replace("__OVERLAY_025__", repr(build_s75.build_overlay_source(alpha=0.25)))
        .replace("__OVERLAY_050__", repr(build_s75.build_overlay_source(alpha=0.50)))
        .replace("__OVERLAY_100__", repr(build_s75.build_overlay_source(alpha=1.00)))
    )

    cells = (
        [_cell("markdown", "bench-credits", BENCH_CREDITS % shard), _cell("code", "bench-setup", setup_src)]
        + nb["cells"]
        + [_cell("code", "bench-eval", eval_src)]
    )
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))

    nb["cells"] = cells
    out_dir = ROOT / "kaggle/community" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    ds = list(meta["dataset_sources"])
    for extra in ("mikaso67/msms-rr-v1", DATA_ID):
        if extra not in ds:
            ds.append(extra)
    meta.update(
        id=f"mikaso67/{slug}",
        title=slug,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        dataset_sources=ds,
    )
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--repair-s2", action="store_true")
    args = parser.parse_args()

    if args.repair_s2:
        sel = repair_s2_benchmark_dataset(skip_upload=args.skip_upload)
        print("Repaired s2 selection:", json.dumps({k: v for k, v in sel.items() if k not in ("remove_ik14", "remove_keys")}, indent=2))
        kdir = build_harness_kernel("s2")
        print(f"Rebuilt harness kernel s2: {kdir}")
        return

    sel = build_benchmark_dataset(skip_upload=args.skip_upload)
    print("Benchmark selection:", json.dumps({k: v for k, v in sel.items() if k not in ("remove_ik14", "remove_keys")}, indent=2))
    for shard in ("s1", "s2"):
        kdir = build_harness_kernel(shard)
        print(f"Built harness kernel {shard}: {kdir}")


if __name__ == "__main__":
    main()
