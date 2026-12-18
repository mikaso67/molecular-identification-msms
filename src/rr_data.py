"""Data preparation, in-silico fragmentation and baseline evaluation for the spectrum-fragment reranker."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from sklearn.model_selection import GroupShuffleSplit

from src.metric import structure_key
from src.pubchem_index import load_index

RDLogger.DisableLog("rdApp.*")

SEED = 42
MAX_WORKERS = 4
MAX_PEAKS = 100
PRECURSOR_CUT = 0.5
MAX_NEGATIVES = 49
LOW_NEGATIVES_THRESHOLD = 5
MAX_FRAG_MASSES = 2000
MATCH_TOL = 0.01
VAL_FRACTION = 0.10
TOP_K = 25
MASS_WINDOW_TOL = 1e-4
PUBCHEM_PROBE = 140
FORMULA_COCO_TARGET = 35
FORMULA_POOL_TARGET = 65
MIN_FORMULA_POOL_FOR_FALLBACK = 52
SPECTRUM_BLOCK_SIZE = 200_000
FRAG_BATCH_SIZE = 50_000
FORMULA_BATCH_SIZE = 500
H_SHIFTS = np.array([-2, -1, 0, 1, 2], dtype=np.float64)

AMU = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
}
H_MASS = AMU["H"]
E_MASS = 0.00054857990
PROTON = H_MASS - E_MASS
_PT = Chem.GetPeriodicTable()
_WORKER_CTX: dict[str, Any] = {}


def clamp_workers(workers: int) -> int:
    """Enforce the 4-worker CPU cap."""
    return max(1, min(int(workers), MAX_WORKERS))


def stable_seed(*parts: object) -> int:
    """Deterministic 64-bit integer seed derived from arbitrary parts."""
    text = "|".join(str(p) for p in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


@njit(cache=True)
def clean_rr_spectrum(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep peaks <= precursor_mz - 0.5, top 100 by intensity, sorted by m/z, sqrt and L1-normalized."""
    cutoff = precursor_mz - PRECURSOR_CUT
    n = min(len(mz), len(intensity))
    keep = np.zeros(n, dtype=np.bool_)
    n_keep = 0
    for i in range(n):
        m = mz[i]
        it = intensity[i]
        if np.isfinite(m) and np.isfinite(it) and m > 0.0 and it > 0.0 and m <= cutoff:
            keep[i] = True
            n_keep += 1
    if n_keep == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    kept_mz = np.empty(n_keep, np.float64)
    kept_int = np.empty(n_keep, np.float64)
    idx = 0
    for i in range(n):
        if keep[i]:
            kept_mz[idx] = mz[i]
            kept_int[idx] = intensity[i]
            idx += 1

    if n_keep > MAX_PEAKS:
        top = np.argsort(-kept_int, kind="mergesort")[:MAX_PEAKS]
        kept_mz = kept_mz[top]
        kept_int = kept_int[top]

    order = np.argsort(kept_mz, kind="mergesort")
    out_mz = kept_mz[order].astype(np.float32)
    sq = np.sqrt(kept_int[order])
    total = np.sum(sq)
    if total <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    out_int = (sq / total).astype(np.float32)
    return out_mz, out_int


@njit(cache=True)
def clean_rr_batch(
    mz: np.ndarray,
    intensity: np.ndarray,
    offsets: np.ndarray,
    precursor_mz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean every spectrum in a flat batch; returns flat peaks and new offsets."""
    n = len(offsets) - 1
    out_mz = np.empty(len(mz), np.float32)
    out_int = np.empty(len(mz), np.float32)
    new_offsets = np.zeros(n + 1, np.int64)
    filled = 0
    for i in range(n):
        lo, hi = offsets[i], offsets[i + 1]
        cmz, cint = clean_rr_spectrum(mz[lo:hi], intensity[lo:hi], precursor_mz[i])
        end = filled + len(cmz)
        out_mz[filled:end] = cmz
        out_int[filled:end] = cint
        filled = end
        new_offsets[i + 1] = filled
    return out_mz[:filled], out_int[:filled], new_offsets


@njit(cache=True)
def _find(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True)
def _emit_cut_masses(
    n_atoms: int,
    weights: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    cut1: int,
    cut2: int,
    parent: np.ndarray,
    acc: np.ndarray,
    out: np.ndarray,
    cnt: int,
) -> int:
    for a in range(n_atoms):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n_atoms
    for e in range(len(ea)):
        if e == cut1 or e == cut2:
            continue
        ra = _find(parent, ea[e])
        rb = _find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n_atoms):
        acc[_find(parent, a)] += weights[a]
    for a in range(n_atoms):
        if parent[a] == a:
            out[cnt] = acc[a]
            cnt += 1
    return cnt


@njit(cache=True)
def _enumerate_cuts(
    n_atoms: int,
    weights: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    acyclic: np.ndarray,
    rpairs_a: np.ndarray,
    rpairs_b: np.ndarray,
) -> np.ndarray:
    cap = 2 * len(acyclic) + 2 * len(rpairs_a) + 8
    out = np.empty(cap, np.float64)
    parent = np.empty(n_atoms, np.int64)
    acc = np.empty(n_atoms, np.float64)
    cnt = 0
    for i in range(len(acyclic)):
        cnt = _emit_cut_masses(n_atoms, weights, ea, eb, acyclic[i], -1, parent, acc, out, cnt)
    for i in range(len(rpairs_a)):
        cnt = _emit_cut_masses(n_atoms, weights, ea, eb, rpairs_a[i], rpairs_b[i], parent, acc, out, cnt)
    return out[:cnt]


def _atom_weights(mol: Chem.Mol) -> np.ndarray:
    weights = np.empty(mol.GetNumAtoms(), dtype=np.float64)
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        mass = AMU.get(sym)
        if mass is None:
            mass = _PT.GetMostCommonIsotopeMass(sym)
        weights[atom.GetIdx()] = mass + atom.GetTotalNumHs() * H_MASS
    return weights


def _same_ring_bond_pairs(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    pairs: set[tuple[int, int]] = set()
    for ring in mol.GetRingInfo().BondRings():
        ordered = sorted(ring)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                pairs.add((ordered[i], ordered[j]))
    if not pairs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    ordered_pairs = sorted(pairs)
    return np.array([p[0] for p in ordered_pairs], dtype=np.int64), np.array([p[1] for p in ordered_pairs], dtype=np.int64)


def neutral_fragment_masses(smiles: str) -> np.ndarray:
    """Sorted unique neutral masses from 1-cut acyclic and same-ring 2-cut cleavages."""
    if not isinstance(smiles, str) or not smiles:
        return np.empty(0, dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return np.empty(0, dtype=np.float32)
    bonds = list(mol.GetBonds())
    if not bonds:
        return np.empty(0, dtype=np.float32)
    weights = _atom_weights(mol)
    ea = np.array([b.GetBeginAtomIdx() for b in bonds], dtype=np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in bonds], dtype=np.int64)
    acyclic = np.array([b.GetIdx() for b in bonds if not b.IsInRing()], dtype=np.int64)
    pa, pb = _same_ring_bond_pairs(mol)
    raw = _enumerate_cuts(mol.GetNumAtoms(), weights, ea, eb, acyclic, pa, pb)
    if len(raw) == 0:
        return np.empty(0, dtype=np.float32)
    raw = np.sort(raw)
    keep = np.ones(len(raw), dtype=bool)
    keep[1:] = np.diff(np.round(raw, 5)) != 0
    return raw[keep].astype(np.float32)


def ionic_fragment_masses(
    neutral_masses: np.ndarray,
    polarity: str | int,
    max_masses: int = MAX_FRAG_MASSES,
) -> np.ndarray:
    """Sorted unique ionic fragment m/z for polarity with H shifts -2..+2, capped at max_masses."""
    if len(neutral_masses) == 0:
        return np.empty(0, dtype=np.float32)
    if isinstance(polarity, str):
        sign = 1.0 if polarity.lower().startswith("pos") else -1.0
    else:
        sign = 1.0 if int(polarity) > 0 else -1.0
    shifts = sign * PROTON + H_SHIFTS * H_MASS
    ions = (neutral_masses.astype(np.float64)[:, None] + shifts[None, :]).ravel()
    ions = ions[ions > 0.0]
    if len(ions) == 0:
        return np.empty(0, dtype=np.float32)
    ions = np.sort(ions)
    keep = np.ones(len(ions), dtype=bool)
    keep[1:] = np.diff(np.round(ions, 5)) != 0
    return ions[keep][:max_masses].astype(np.float32)


@njit(cache=True)
def explained_intensity(
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    frag_mz: np.ndarray,
    tolerance: float = MATCH_TOL,
) -> float:
    """Sum of intensities of spectrum peaks matched within tolerance to any sorted fragment m/z."""
    n_peaks = len(peak_mz)
    n_frags = len(frag_mz)
    if n_peaks == 0 or n_frags == 0:
        return 0.0
    total = 0.0
    j = 0
    for i in range(n_peaks):
        mz = peak_mz[i]
        lo = mz - tolerance
        hi = mz + tolerance
        while j < n_frags and frag_mz[j] < lo:
            j += 1
        if j < n_frags and frag_mz[j] <= hi:
            total += peak_intensity[i]
    return total


def load_match_key_map(cache_path: Path) -> dict[str, str]:
    """Load raw inchikey14 -> tautomer-canonical match_key dictionary."""
    table = pl.read_parquet(cache_path, columns=["inchikey14", "match_key"])
    return dict(zip(table["inchikey14"].to_list(), table["match_key"].to_list()))


def _get_taut_enumerator():
    from rdkit.Chem.MolStandardize import rdMolStandardize

    enum = _WORKER_CTX.get("_taut_enum")
    if enum is None:
        enum = rdMolStandardize.TautomerEnumerator()
        enum.SetMaxTautomers(64)
        enum.SetMaxTransforms(64)
        enum.SetReassignStereo(False)
        enum.SetRemoveSp3Stereo(False)
        _WORKER_CTX["_taut_enum"] = enum
    return enum


def canonicalize_smiles_and_noniso(smiles: str) -> tuple[str, str]:
    """Return (non-isomeric canonical SMILES, tautomer-canonical non-isomeric SMILES)."""
    if not isinstance(smiles, str) or not smiles:
        return "", ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, smiles
    Chem.RemoveStereochemistry(mol)
    noniso = Chem.MolToSmiles(mol, isomericSmiles=False)
    try:
        canon_mol = _get_taut_enumerator().Canonicalize(mol)
        canon = Chem.MolToSmiles(canon_mol, isomericSmiles=False)
    except Exception:
        canon = noniso
    return noniso, canon


def canonicalize_smiles_tautomer(smiles: str) -> str:
    """Return tautomer-canonical non-isomeric SMILES."""
    return canonicalize_smiles_and_noniso(smiles)[1]


def _flatten_arrow_list(column) -> tuple[np.ndarray, np.ndarray]:
    lists = column.combine_chunks()
    offsets = lists.offsets.to_numpy().astype(np.int64)
    values = lists.values.to_numpy(zero_copy_only=False).astype(np.float64)[offsets[0] : offsets[-1]]
    return values, offsets - offsets[0]


def prepare_cleaned_spectra(
    train_path: Path,
    mk_cache_path: Path,
    out_dir: Path,
    max_rows: int | None = None,
    keep_row_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stream train.parquet row groups, clean spectra, resolve truth keys, and write cleaned chunks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_file = out_dir / "cleaned_meta.parquet"
    summary_file = out_dir / "clean_summary.json"
    existing = sorted(out_dir.glob("clean_*.parquet"))
    if meta_file.exists() and summary_file.exists() and existing and max_rows is None:
        meta = pl.read_parquet(meta_file)
        info = json.loads(summary_file.read_text(encoding="utf-8"))
        return {
            "meta": meta,
            "total_raw": info["total_raw"],
            "dropped_masked": info.get("dropped_masked", 0),
            "dropped_empty": info["dropped_empty"],
            "files": existing,
        }

    mk_map = load_match_key_map(mk_cache_path)
    pf = pq.ParquetFile(train_path)
    cols = [
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "ionization_mode",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    total_raw = 0
    dropped_masked = 0
    dropped_empty = 0
    meta_parts: list[pl.DataFrame] = []
    files: list[Path] = []
    global_idx = 0
    per_group_cap = max(1, (max_rows + pf.num_row_groups - 1) // pf.num_row_groups) if max_rows is not None else None

    for g in range(pf.num_row_groups):
        if max_rows is not None and total_raw >= max_rows:
            break
        table = pf.read_row_group(g, columns=cols)
        n_group = len(table)
        if max_rows is not None:
            take = min(n_group, per_group_cap, max_rows - total_raw)
            if take < n_group:
                table = table.slice(0, take)
        else:
            take = n_group
        total_raw += take

        mz_flat, mz_off = _flatten_arrow_list(table["ms2_mzs"])
        int_flat, int_off = _flatten_arrow_list(table["ms2_normalized_intensities"])
        assert np.array_equal(mz_off, int_off)
        prec = table["precursor_mz"].to_numpy().astype(np.float64)
        cmz, cint, coff = clean_rr_batch(mz_flat, int_flat, mz_off, prec)

        lengths = np.diff(coff)
        if keep_row_mask is not None:
            row_allowed = np.asarray(keep_row_mask[global_idx : global_idx + take], dtype=bool)
            dropped_masked += int((~row_allowed).sum())
            dropped_empty += int((row_allowed & (lengths == 0)).sum())
            keep_mask = row_allowed & (lengths > 0)
        else:
            keep_mask = lengths > 0
            dropped_empty += int((~keep_mask).sum())
        kept_indices = np.flatnonzero(keep_mask)

        raw_iks = table["inchikey14"].to_pylist()
        smiles_list = table["normalized_smiles"].to_pylist()
        formulas = table["molecular_formula"].to_pylist()
        modes = table["ionization_mode"].to_pylist()
        adducts = table["adduct"].to_pylist()

        rows = []
        for idx in kept_indices:
            i = int(idx)
            sid = global_idx + i
            rik = raw_iks[i]
            smi = smiles_list[i]
            tik = mk_map.get(rik)
            if tik is None:
                tik = structure_key(smi) or rik
                mk_map[rik] = tik
            lo, hi = int(coff[i]), int(coff[i + 1])
            rows.append((
                sid,
                modes[i],
                float(prec[i]),
                adducts[i],
                formulas[i],
                cmz[lo:hi].tolist(),
                cint[lo:hi].tolist(),
                smi,
                tik,
            ))
        global_idx += n_group

        schema = {
            "spectrum_id": pl.Int64,
            "polarity": pl.String,
            "precursor_mz": pl.Float64,
            "adduct": pl.String,
            "formula": pl.String,
            "peak_mz": pl.List(pl.Float32),
            "peak_intensity": pl.List(pl.Float32),
            "truth_smiles": pl.String,
            "truth_inchikey14": pl.String,
        }
        df_chunk = pl.DataFrame(rows, schema=schema, orient="row")
        chunk_path = out_dir / f"clean_{g:04d}.parquet"
        df_chunk.write_parquet(chunk_path)
        files.append(chunk_path)
        meta_parts.append(df_chunk.select(["spectrum_id", "formula", "truth_inchikey14", "truth_smiles"]))

    meta = pl.concat(meta_parts) if meta_parts else pl.DataFrame(
        schema={"spectrum_id": pl.Int64, "formula": pl.String, "truth_inchikey14": pl.String, "truth_smiles": pl.String}
    )
    meta.write_parquet(meta_file)
    summary_file.write_text(
        json.dumps({"total_raw": total_raw, "dropped_masked": dropped_masked, "dropped_empty": dropped_empty}),
        encoding="utf-8",
    )
    return {
        "meta": meta,
        "total_raw": total_raw,
        "dropped_masked": dropped_masked,
        "dropped_empty": dropped_empty,
        "files": files,
    }


def _heavy_skeleton_mol(mol: Chem.Mol) -> str:
    """Heavy-atom graph without bond orders, charges or hydrogens: invariant under tautomerism."""
    graph = Chem.RWMol()
    idx_map: dict[int, int] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        idx_map[atom.GetIdx()] = graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in idx_map and v in idx_map:
            graph.AddBond(idx_map[u], idx_map[v], Chem.BondType.SINGLE)
    for atom in graph.GetAtoms():
        atom.SetNoImplicit(True)
    graph.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(graph)
    return Chem.MolToSmiles(graph, canonical=True)


def _resolve_candidate_key(
    raw_ik14: str,
    smiles: str,
    mol: Chem.Mol,
    mk_map: dict[str, str],
    seen_skels: set[str],
) -> str | None:
    cached = mk_map.get(raw_ik14)
    if cached is not None:
        return cached
    skel = _heavy_skeleton_mol(mol)
    if skel in seen_skels:
        return structure_key(smiles)
    seen_skels.add(skel)
    return raw_ik14


def _worker_init_formula(pubchem_dir: str, mk_cache_path: str, train_iks_list: list[str]) -> None:
    RDLogger.DisableLog("rdApp.*")
    _WORKER_CTX["index"] = load_index(pubchem_dir)
    _WORKER_CTX["mk_map"] = load_match_key_map(Path(mk_cache_path))
    _WORKER_CTX["train_iks"] = set(train_iks_list)


def _seed_train_skeletons(train_smiles_list: list[str]) -> set[str]:
    skels: set[str] = set()
    for smi in train_smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            skels.add(_heavy_skeleton_mol(mol))
    return skels


def _collect_one_formula(item: tuple) -> list[tuple[str, str, str, str, bool]]:
    formula, exact_mass, coco_rows, cp_train_rows, train_smiles_list = item
    idx = _WORKER_CTX["index"]
    mk_map = _WORKER_CTX["mk_map"]
    train_iks = _WORKER_CTX["train_iks"]
    rng = np.random.default_rng(stable_seed(SEED, formula))
    seen_skels = _seed_train_skeletons(train_smiles_list)
    pool: dict[str, tuple[str, str, bool]] = {}

    if coco_rows:
        added_coco = 0
        for pos in rng.permutation(len(coco_rows)):
            cik, csmi = coco_rows[int(pos)]
            if "." in csmi:
                continue
            cmol = Chem.MolFromSmiles(csmi)
            if cmol is None:
                continue
            cmk = _resolve_candidate_key(cik, csmi, cmol, mk_map, seen_skels)
            if not cmk or cmk in pool:
                continue
            pool[cmk] = (csmi, "coconut", cmk in train_iks)
            added_coco += 1
            if added_coco >= FORMULA_COCO_TARGET:
                break

    if exact_mass is not None and 100.0 <= exact_mass <= 1500.0 and len(pool) < FORMULA_POOL_TARGET:
        lo = int(np.searchsorted(idx.mass, exact_mass - MASS_WINDOW_TOL, side="left"))
        hi = int(np.searchsorted(idx.mass, exact_mass + MASS_WINDOW_TOL, side="right"))
        n = hi - lo
        if n > 0:
            rows = np.arange(lo, hi)[rng.permutation(n)] if n <= PUBCHEM_PROBE else lo + rng.choice(n, size=PUBCHEM_PROBE, replace=False)
            for r in rows:
                pik = idx.ik14[int(r)].decode()
                psmi = idx.smiles_at(int(r))
                if "." in psmi:
                    continue
                pmol = Chem.MolFromSmiles(psmi)
                if pmol is None or rdMolDescriptors.CalcMolFormula(pmol) != formula:
                    continue
                pmk = _resolve_candidate_key(pik, psmi, pmol, mk_map, seen_skels)
                if not pmk or pmk in pool:
                    continue
                pool[pmk] = (psmi, "pubchem", pmk in train_iks)
                if len(pool) >= FORMULA_POOL_TARGET:
                    break

    if len(pool) < MIN_FORMULA_POOL_FOR_FALLBACK and cp_train_rows:
        for pos in rng.permutation(len(cp_train_rows)):
            cik, csmi = cp_train_rows[int(pos)]
            if "." in csmi:
                continue
            cmk = mk_map.get(cik) or structure_key(csmi)
            if not cmk or cmk in pool:
                continue
            pool[cmk] = (csmi, "candidate_pool", cmk in train_iks)
            if len(pool) >= MIN_FORMULA_POOL_FOR_FALLBACK:
                break

    return [(formula, ik, smi, src, in_tr) for ik, (smi, src, in_tr) in pool.items()]


def _collect_formula_batch(batch: list[tuple]) -> list[tuple[str, str, str, str, bool]]:
    out: list[tuple[str, str, str, str, bool]] = []
    for item in batch:
        out.extend(_collect_one_formula(item))
    return out


def _prepare_formula_items(
    remaining: list[str],
    train_structures: pl.DataFrame,
    candidate_pool_path: Path,
    mk_map: dict[str, str],
) -> tuple[list[tuple], list[str]]:
    train_iks = [mk_map.get(ik, ik) for ik in train_structures["inchikey14"].to_list()]
    mass_by_form: dict[str, float] = {}
    train_smiles_by_form: dict[str, list[str]] = {}
    for smi, form, mass in train_structures.select(["smiles", "formula", "exact_mass"]).iter_rows():
        mass_by_form.setdefault(form, float(mass))
        train_smiles_by_form.setdefault(form, []).append(smi)

    cp = pl.read_parquet(candidate_pool_path, columns=["inchikey14", "smiles", "formula", "in_coconut", "in_train"])
    coco_by_form: dict[str, list[tuple[str, str]]] = {}
    cp_train_by_form: dict[str, list[tuple[str, str]]] = {}
    wanted = set(remaining)
    for ik, smi, form, in_co, in_tr in cp.iter_rows():
        if form not in wanted:
            continue
        if in_co:
            coco_by_form.setdefault(form, []).append((ik, smi))
        elif in_tr:
            cp_train_by_form.setdefault(form, []).append((ik, smi))

    items = [
        (
            f,
            mass_by_form.get(f),
            coco_by_form.get(f, []),
            cp_train_by_form.get(f, []),
            train_smiles_by_form.get(f, []),
        )
        for f in remaining
    ]
    return items, train_iks


def build_formula_pools(
    target_formulas: list[str],
    train_structures: pl.DataFrame,
    candidate_pool_path: Path,
    pubchem_dir: Path,
    mk_cache_path: Path,
    out_path: Path,
    workers: int = MAX_WORKERS,
) -> pl.DataFrame:
    """Build or resume per-formula isomer pools from coconut, pubchem_own, and candidate_pool."""
    if out_path.exists():
        return pl.read_parquet(out_path)
    part_dir = out_path.parent / "formula_pool_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    existing_parts: list[pl.DataFrame] = []
    done_formulas: set[str] = set()
    for p in sorted(part_dir.glob("part_*.parquet")):
        df_p = pl.read_parquet(p)
        existing_parts.append(df_p)
        done_formulas.update(df_p["formula"].unique().to_list())

    remaining = sorted(set(target_formulas) - done_formulas)
    schema = {
        "formula": pl.String,
        "inchikey14": pl.String,
        "smiles": pl.String,
        "source": pl.String,
        "in_train": pl.Boolean,
    }
    if remaining:
        mk_map = load_match_key_map(mk_cache_path)
        items, train_iks = _prepare_formula_items(remaining, train_structures, candidate_pool_path, mk_map)
        n_workers = clamp_workers(workers)
        batch_size = max(10, min(FORMULA_BATCH_SIZE, len(items) // max(1, n_workers * 4)))
        batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
        next_part = len(existing_parts)
        if n_workers == 1:
            _worker_init_formula(str(pubchem_dir), str(mk_cache_path), train_iks)
            for batch in batches:
                df_p = pl.DataFrame(_collect_formula_batch(batch), schema=schema, orient="row")
                df_p.write_parquet(part_dir / f"part_{next_part:04d}.parquet")
                existing_parts.append(df_p)
                next_part += 1
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_worker_init_formula,
                initargs=(str(pubchem_dir), str(mk_cache_path), train_iks),
            ) as pool:
                for b_idx, rows in enumerate(pool.map(_collect_formula_batch, batches), 1):
                    df_p = pl.DataFrame(rows, schema=schema, orient="row")
                    df_p.write_parquet(part_dir / f"part_{next_part:04d}.parquet")
                    existing_parts.append(df_p)
                    next_part += 1
                    if b_idx % 10 == 0 or b_idx == len(batches):
                        print(f"  [formula_pools] batch {b_idx}/{len(batches)}", flush=True)

    full_df = pl.concat(existing_parts) if existing_parts else pl.DataFrame(schema=schema)
    tmp = out_path.with_suffix(".parquet.tmp")
    full_df.write_parquet(tmp)
    tmp.replace(out_path)
    return full_df


def _frag_worker_init() -> None:
    RDLogger.DisableLog("rdApp.*")
    neutral_fragment_masses("CCO")


def _frag_worker_batch(pairs: list[tuple[str, str]]) -> list[tuple[str, str, list[float], int]]:
    out = []
    for ik, smi in pairs:
        masses = neutral_fragment_masses(smi)
        out.append((ik, smi, masses.tolist(), int(len(masses))))
    return out


def build_fragment_cache(
    candidates: list[tuple[str, str]],
    cache_dir: Path,
    workers: int = MAX_WORKERS,
) -> dict[str, int]:
    """Compute and cache sorted neutral fragment masses per unique InChIKey14, resumable."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_iks: set[str] = set()
    existing = sorted(cache_dir.glob("part_*.parquet"))
    for p in existing:
        done_iks.update(pl.read_parquet(p, columns=["inchikey14"])["inchikey14"].to_list())

    missing: list[tuple[str, str]] = []
    seen: set[str] = set()
    for ik, smi in candidates:
        if ik not in done_iks and ik not in seen:
            seen.add(ik)
            missing.append((ik, smi))

    if missing:
        n_workers = clamp_workers(workers)
        next_part = len(existing)
        schema = {
            "inchikey14": pl.String,
            "smiles": pl.String,
            "neutral_masses": pl.List(pl.Float32),
            "n_neutral_frags": pl.Int32,
        }
        if n_workers == 1:
            _frag_worker_init()
            for start in range(0, len(missing), FRAG_BATCH_SIZE):
                chunk = missing[start : start + FRAG_BATCH_SIZE]
                rows = _frag_worker_batch(chunk)
                tmp_path = cache_dir / f"part_{next_part:04d}.parquet.tmp"
                final_path = cache_dir / f"part_{next_part:04d}.parquet"
                pl.DataFrame(rows, schema=schema, orient="row").write_parquet(tmp_path)
                tmp_path.replace(final_path)
                next_part += 1
        else:
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_frag_worker_init) as pool:
                for start in range(0, len(missing), FRAG_BATCH_SIZE):
                    chunk = missing[start : start + FRAG_BATCH_SIZE]
                    sub_batch = max(500, min(5000, len(chunk) // max(1, n_workers * 4)))
                    sub_batches = [chunk[i : i + sub_batch] for i in range(0, len(chunk), sub_batch)]
                    rows = []
                    for res in pool.map(_frag_worker_batch, sub_batches):
                        rows.extend(res)
                    tmp_path = cache_dir / f"part_{next_part:04d}.parquet.tmp"
                    final_path = cache_dir / f"part_{next_part:04d}.parquet"
                    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(tmp_path)
                    tmp_path.replace(final_path)
                    next_part += 1
                    done_count = min(start + FRAG_BATCH_SIZE, len(missing))
                    print(f"  [fragment_cache] {done_count}/{len(missing)} computed", flush=True)

    return {"cached_before": len(done_iks), "newly_computed": len(missing), "total_unique": len(done_iks) + len(missing)}


def load_fragment_cache(cache_dir: Path, target_iks: set[str] | None = None) -> dict[str, np.ndarray]:
    """Load cached neutral fragment masses (optionally filtered to target_iks)."""
    out: dict[str, np.ndarray] = {}
    for p in sorted(cache_dir.glob("part_*.parquet")):
        df = pl.read_parquet(p, columns=["inchikey14", "neutral_masses"])
        if target_iks is not None:
            df = df.filter(pl.col("inchikey14").is_in(list(target_iks)))
        for ik, masses in df.iter_rows():
            out[ik] = np.asarray(masses, dtype=np.float32)
    return out


def compute_strict_split(
    truth_keys: np.ndarray,
    val_size: float = VAL_FRACTION,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """GroupShuffleSplit by tautomer-canonical InChIKey14; returns (train_idx, val_idx)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    dummy = np.arange(len(truth_keys))
    train_idx, val_idx = next(splitter.split(dummy, groups=truth_keys))
    train_set = set(truth_keys[train_idx].tolist())
    val_set = set(truth_keys[val_idx].tolist())
    overlap = train_set & val_set
    assert len(overlap) == 0, f"Leakage: {len(overlap)} shared InChIKey14 between train and val"
    return train_idx, val_idx


def select_candidates_for_spectrum(
    spectrum_id: int,
    truth_ik14: str,
    formula_cands: list[tuple[str, str, bool]],
    train_split_iks: set[str],
    max_negatives: int = MAX_NEGATIVES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Select up to 49 negative isomers + truth, shuffle deterministically, and track flags."""
    rng = np.random.default_rng([seed, int(spectrum_id)])
    eligible = [(ik, src, in_tr) for ik, src, in_tr in formula_cands if ik != truth_ik14]
    if len(eligible) > max_negatives:
        chosen_pos = rng.choice(len(eligible), size=max_negatives, replace=False)
        negs = [eligible[int(p)] for p in chosen_pos]
    else:
        negs = eligible

    items = [(truth_ik14, "train", True)] + negs
    perm = rng.permutation(len(items))
    shuffled = [items[int(p)] for p in perm]
    truth_index = int(np.flatnonzero(perm == 0)[0])

    cand_iks = [x[0] for x in shuffled]
    cand_srcs = [x[1] for x in shuffled]
    cand_in_train = [bool(x[2]) for x in shuffled]
    cand_in_train_split = [ik in train_split_iks for ik in cand_iks]
    has_val_neg_in_train = any((ik in train_split_iks) and (ik != truth_ik14) for ik in cand_iks)
    n_neg = len(negs)
    return {
        "truth_index": truth_index,
        "n_candidates": len(shuffled),
        "n_negatives": n_neg,
        "low_negatives": n_neg < LOW_NEGATIVES_THRESHOLD,
        "has_val_neg_in_train": has_val_neg_in_train,
        "candidate_inchikey14": cand_iks,
        "candidate_sources": cand_srcs,
        "candidate_in_train": cand_in_train,
        "candidate_in_train_split": cand_in_train_split,
    }


def _block_schema() -> dict[str, pl.DataType]:
    return {
        "spectrum_id": pl.Int64,
        "polarity": pl.String,
        "precursor_mz": pl.Float64,
        "adduct": pl.String,
        "formula": pl.String,
        "peak_mz": pl.List(pl.Float32),
        "peak_intensity": pl.List(pl.Float32),
        "truth_smiles": pl.String,
        "truth_inchikey14": pl.String,
        "truth_index": pl.Int16,
        "n_candidates": pl.Int16,
        "n_negatives": pl.Int16,
        "low_negatives": pl.Boolean,
        "has_val_neg_in_train": pl.Boolean,
        "candidate_inchikey14": pl.List(pl.String),
        "candidate_sources": pl.List(pl.String),
        "candidate_in_train": pl.List(pl.Boolean),
        "candidate_in_train_split": pl.List(pl.Boolean),
    }


def _flush_block(rows: list[tuple], out_dir: Path, part_idx: int) -> int:
    if not rows:
        return part_idx
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"part_{part_idx:04d}.parquet.tmp"
    final = out_dir / f"part_{part_idx:04d}.parquet"
    pl.DataFrame(rows, schema=_block_schema(), orient="row").write_parquet(tmp)
    tmp.replace(final)
    return part_idx + 1


def _build_pool_lookup(
    formula_pools_df: pl.DataFrame,
    train_split_iks: set[str],
) -> dict[str, list[tuple[str, str, bool, bool]]]:
    pool_by_form: dict[str, list[tuple[str, str, bool, bool]]] = {}
    for form, ik, src, in_tr in formula_pools_df.select(["formula", "inchikey14", "source", "in_train"]).iter_rows():
        pool_by_form.setdefault(form, []).append((ik, src, bool(in_tr), ik in train_split_iks))
    return pool_by_form


def _select_fast(
    spectrum_id: int,
    truth_ik14: str,
    truth_in_train_split: bool,
    pool_entries: list[tuple[str, str, bool, bool]],
    max_negatives: int,
    seed: int,
) -> tuple[int, int, int, bool, bool, list[str], list[str], list[bool], list[bool]]:
    rng = np.random.default_rng([seed, int(spectrum_id)])
    eligible = [e for e in pool_entries if e[0] != truth_ik14]
    if len(eligible) > max_negatives:
        chosen = rng.choice(len(eligible), size=max_negatives, replace=False)
        negs = [eligible[int(p)] for p in chosen]
    else:
        negs = eligible
    items = [(truth_ik14, "train", True, truth_in_train_split)] + negs
    perm = rng.permutation(len(items))
    shuffled = [items[int(p)] for p in perm]
    truth_index = int(np.flatnonzero(perm == 0)[0])
    cand_iks = [x[0] for x in shuffled]
    cand_srcs = [x[1] for x in shuffled]
    cand_in_train = [x[2] for x in shuffled]
    cand_in_train_split = [x[3] for x in shuffled]
    has_val_neg_in_train = any(x[3] and x[0] != truth_ik14 for x in shuffled)
    n_neg = len(negs)
    return (
        truth_index,
        len(shuffled),
        n_neg,
        n_neg < LOW_NEGATIVES_THRESHOLD,
        has_val_neg_in_train,
        cand_iks,
        cand_srcs,
        cand_in_train,
        cand_in_train_split,
    )


def _worker_init_assemble(formula_pools_path: str, train_split_iks_list: list[str], val_sids_list: list[int]) -> None:
    df = pl.read_parquet(formula_pools_path)
    tr_set = set(train_split_iks_list)
    _WORKER_CTX["pool_by_form"] = _build_pool_lookup(df, tr_set)
    _WORKER_CTX["train_split_iks"] = tr_set
    _WORKER_CTX["val_sids"] = set(val_sids_list)


def _assemble_one_clean_file(args: tuple[str, int, str, str, int]) -> dict[str, Any]:
    clean_file, part_idx, train_dir_str, val_dir_str, seed = args
    pool_by_form = _WORKER_CTX["pool_by_form"]
    val_sids = _WORKER_CTX["val_sids"]
    train_buf: list[tuple] = []
    val_buf: list[tuple] = []
    neg_counts: list[int] = []
    src_counts = {"coconut": 0, "pubchem": 0, "candidate_pool": 0, "train": 0}
    stats = {
        "n_train_spectra": 0,
        "n_val_spectra": 0,
        "n_low_negatives_train": 0,
        "n_low_negatives_val": 0,
        "val_spectra_with_neg_in_train_split": 0,
        "val_neg_in_train_split_pairs": 0,
        "val_neg_in_full_train_pairs": 0,
        "train_neg_in_full_train_pairs": 0,
    }
    df = pl.read_parquet(clean_file)
    for sid, pol, prec, add, form, pmz, pint, tsmi, tik in df.iter_rows():
        is_val = sid in val_sids
        tidx, nc, nneg, low_neg, val_neg_tr, ciks, csrcs, cint, cints = _select_fast(
            sid, tik, not is_val, pool_by_form.get(form, []), MAX_NEGATIVES, seed
        )
        row = (sid, pol, prec, add, form, pmz, pint, tsmi, tik, tidx, nc, nneg, low_neg, val_neg_tr, ciks, csrcs, cint, cints)
        neg_counts.append(nneg)
        for s in csrcs:
            src_counts[s] = src_counts.get(s, 0) + 1
        n_full = sum(1 for i, f in enumerate(cint) if f and i != tidx)
        n_tr_sp = sum(1 for i, f in enumerate(cints) if f and i != tidx)
        if is_val:
            stats["n_val_spectra"] += 1
            stats["n_low_negatives_val"] += int(low_neg)
            stats["val_spectra_with_neg_in_train_split"] += int(val_neg_tr)
            stats["val_neg_in_train_split_pairs"] += n_tr_sp
            stats["val_neg_in_full_train_pairs"] += n_full
            val_buf.append(row)
        else:
            stats["n_train_spectra"] += 1
            stats["n_low_negatives_train"] += int(low_neg)
            stats["train_neg_in_full_train_pairs"] += n_full
            train_buf.append(row)

    _flush_block(train_buf, Path(train_dir_str), part_idx)
    _flush_block(val_buf, Path(val_dir_str), part_idx)
    stats["neg_counts"] = neg_counts
    stats["src_counts"] = src_counts
    return stats


def assemble_split_blocks(
    clean_files: list[Path],
    formula_pools_path: Path,
    val_spectrum_ids: set[int],
    train_split_iks: set[str],
    out_root: Path,
    workers: int = MAX_WORKERS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Assemble candidate lists and write train/ and val/ sharded parquets."""
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    for d in (train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("part_*.parquet"):
            old.unlink()

    tasks = [(str(f), idx, str(train_dir), str(val_dir), seed) for idx, f in enumerate(clean_files)]
    n_workers = 1 if len(tasks) <= 1 or workers <= 1 else clamp_workers(workers)
    train_iks_list = list(train_split_iks)
    val_sids_list = list(val_spectrum_ids)

    if n_workers == 1:
        _worker_init_assemble(str(formula_pools_path), train_iks_list, val_sids_list)
        parts_stats = [_assemble_one_clean_file(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init_assemble,
            initargs=(str(formula_pools_path), train_iks_list, val_sids_list),
        ) as pool:
            parts_stats = list(pool.map(_assemble_one_clean_file, tasks))

    totals = {
        "n_train_spectra": 0,
        "n_val_spectra": 0,
        "n_low_negatives_train": 0,
        "n_low_negatives_val": 0,
        "val_spectra_with_neg_in_train_split": 0,
        "val_neg_in_train_split_pairs": 0,
        "val_neg_in_full_train_pairs": 0,
        "train_neg_in_full_train_pairs": 0,
    }
    neg_counts: list[int] = []
    src_counts = {"coconut": 0, "pubchem": 0, "candidate_pool": 0, "train": 0}
    for st in parts_stats:
        for k in totals:
            totals[k] += st[k]
        neg_counts.extend(st["neg_counts"])
        for s, c in st["src_counts"].items():
            src_counts[s] = src_counts.get(s, 0) + c

    totals["neg_distribution"] = _summarize_distribution(neg_counts)
    totals["candidate_source_counts"] = src_counts
    return totals


def _summarize_distribution(values: list[int] | np.ndarray) -> dict[str, float | int]:
    if len(values) == 0:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": int(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": round(float(arr.mean()), 4),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
    }


def summarize_fragment_distribution(cache_dir: Path) -> dict[str, Any]:
    """Compute neutral and estimated ionic fragment count distributions from the fragment cache."""
    neutral_counts: list[int] = []
    for p in sorted(cache_dir.glob("part_*.parquet")):
        df = pl.read_parquet(p, columns=["n_neutral_frags"])
        neutral_counts.extend(df["n_neutral_frags"].to_list())
    arr = np.asarray(neutral_counts, dtype=np.int64)
    ionic_upper = np.minimum(arr * len(H_SHIFTS), MAX_FRAG_MASSES)
    return {
        "n_unique_candidates": int(len(arr)),
        "neutral_fragments": _summarize_distribution(arr),
        "ionic_masses_upper_bound": _summarize_distribution(ionic_upper),
        "candidates_hitting_2000_cap_bound": int((arr * len(H_SHIFTS) > MAX_FRAG_MASSES).sum()),
    }


def random_mrr_expected(n_candidates: int, k: int = TOP_K) -> float:
    """Analytical expected MRR@k for a uniform random ranking of n_candidates."""
    if n_candidates <= 0:
        return 0.0
    m = min(n_candidates, k)
    return sum(1.0 / r for r in range(1, m + 1)) / n_candidates


def rank_candidates_explained(
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    polarity: str,
    cand_iks: list[str],
    ion_cache: dict[tuple[str, str], np.ndarray],
    frag_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Score and rank candidates by explained intensity descending (stable tie-break)."""
    scores = np.empty(len(cand_iks), dtype=np.float64)
    for i, ik in enumerate(cand_iks):
        key = (ik, polarity)
        ions = ion_cache.get(key)
        if ions is None:
            neutral = frag_cache.get(ik)
            ions = np.empty(0, dtype=np.float32) if neutral is None else ionic_fragment_masses(neutral, polarity, MAX_FRAG_MASSES)
            if len(ion_cache) < 600_000:
                ion_cache[key] = ions
        scores[i] = explained_intensity(peak_mz, peak_intensity, ions, MATCH_TOL)
    order = np.argsort(-scores, kind="mergesort")
    return order, scores


def _bucket_label(n_candidates: int) -> str:
    if n_candidates <= 1:
        return "1"
    if n_candidates <= 5:
        return "2-5"
    if n_candidates <= 15:
        return "6-15"
    if n_candidates <= 30:
        return "16-30"
    if n_candidates <= 49:
        return "31-49"
    return "50"


def _eval_worker_init() -> None:
    RDLogger.DisableLog("rdApp.*")
    explained_intensity(np.array([100.0], np.float32), np.array([1.0], np.float32), np.array([100.0], np.float32), MATCH_TOL)


def _eval_val_batch(args: tuple[list[str], str, int, int]) -> list[tuple[int, float, float, float, float]]:
    val_files_str, frag_dir_str, batch_idx, seed = args
    val_files = [Path(p) for p in val_files_str]
    needed_iks: set[str] = set()
    dfs: list[pl.DataFrame] = []
    for vf in val_files:
        df = pl.read_parquet(
            vf,
            columns=["polarity", "peak_mz", "peak_intensity", "truth_inchikey14", "n_candidates", "candidate_inchikey14"],
        )
        dfs.append(df)
        needed_iks.update(df["candidate_inchikey14"].explode().to_list())
    frag_cache = load_fragment_cache(Path(frag_dir_str), needed_iks)
    ion_cache: dict[tuple[str, str], np.ndarray] = {}
    rng = np.random.default_rng([seed, batch_idx])

    out: list[tuple[int, float, float, float, float]] = []
    for df in dfs:
        for pol, pmz, pint, tik, n_cand, ciks in df.iter_rows():
            mz_arr = np.asarray(pmz, dtype=np.float32)
            int_arr = np.asarray(pint, dtype=np.float32)
            order, _ = rank_candidates_explained(mz_arr, int_arr, pol, ciks, ion_cache, frag_cache)
            ranked_iks = [ciks[int(idx)] for idx in order[:TOP_K]]
            if tik in ranked_iks:
                rank = ranked_iks.index(tik) + 1
                rr = 1.0 / rank
                t1 = 1.0 if rank == 1 else 0.0
            else:
                rr = 0.0
                t1 = 0.0

            rexp = random_mrr_expected(n_cand, TOP_K)
            rperm = rng.permutation(n_cand)
            r_pos = int(np.flatnonzero([ciks[int(idx)] == tik for idx in rperm])[0]) + 1
            remp = 1.0 / r_pos if r_pos <= TOP_K else 0.0
            out.append((int(n_cand), rr, t1, rexp, remp))
    return out


def evaluate_baseline(
    val_dir: Path,
    frag_cache_dir: Path,
    seed: int = SEED,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate the unlearned explained-intensity baseline on val blocks."""
    val_files = sorted(val_dir.glob("part_*.parquet"))
    n_workers = 1 if len(val_files) <= 1 or workers <= 1 else clamp_workers(workers)
    groups = [
        ([str(p) for p in val_files[i::n_workers]], str(frag_cache_dir), i, seed)
        for i in range(n_workers)
        if val_files[i::n_workers]
    ]
    if n_workers == 1:
        _eval_worker_init()
        records = [row for g in groups for row in _eval_val_batch(g)]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_eval_worker_init) as pool:
            records = [row for part in pool.map(_eval_val_batch, groups) for row in part]

    mrr_list = [r[1] for r in records]
    top1_list = [r[2] for r in records]
    rand_exp_list = [r[3] for r in records]
    rand_emp_list = [r[4] for r in records]
    rand_top1_list = [1.0 / r[0] for r in records]
    by_n: dict[int, list[tuple[float, float, float]]] = {}
    by_bucket: dict[str, list[tuple[float, float, float]]] = {}
    for n_cand, rr, t1, rexp, _ in records:
        by_n.setdefault(n_cand, []).append((rr, t1, rexp))
        by_bucket.setdefault(_bucket_label(n_cand), []).append((rr, t1, rexp))

    def _agg(rows: list[tuple[float, float, float]]) -> dict[str, Any]:
        arr = np.asarray(rows, dtype=np.float64)
        return {
            "n_spectra": int(len(rows)),
            "mrr_25": round(float(arr[:, 0].mean()), 6),
            "top1": round(float(arr[:, 1].mean()), 6),
            "random_mrr_25_expected": round(float(arr[:, 2].mean()), 6),
        }

    bucket_order = ["1", "2-5", "6-15", "16-30", "31-49", "50"]
    return {
        "n_val_spectra": len(mrr_list),
        "mrr_25": round(float(np.mean(mrr_list)), 6) if mrr_list else 0.0,
        "top1": round(float(np.mean(top1_list)), 6) if top1_list else 0.0,
        "random_mrr_25_expected": round(float(np.mean(rand_exp_list)), 6) if rand_exp_list else 0.0,
        "random_mrr_25_empirical": round(float(np.mean(rand_emp_list)), 6) if rand_emp_list else 0.0,
        "random_top1_expected": round(float(np.mean(rand_top1_list)), 6) if rand_top1_list else 0.0,
        "by_bucket": {b: _agg(by_bucket[b]) for b in bucket_order if b in by_bucket},
        "by_n_candidates": {str(k): _agg(by_n[k]) for k in sorted(by_n)},
    }


def collect_unique_candidates(
    meta_df: pl.DataFrame,
    formula_pools_df: pl.DataFrame,
) -> list[tuple[str, str]]:
    """Unique (inchikey14, smiles) pairs from truth structures and formula pools."""
    seen: dict[str, str] = {}
    for ik, smi in meta_df.select(["truth_inchikey14", "truth_smiles"]).unique("truth_inchikey14").iter_rows():
        seen[ik] = smi
    for ik, smi in formula_pools_df.select(["inchikey14", "smiles"]).unique("inchikey14").iter_rows():
        seen.setdefault(ik, smi)
    return sorted(seen.items())


def run_pipeline(
    train_path: Path,
    train_structures_path: Path,
    candidate_pool_path: Path,
    pubchem_dir: Path,
    mk_cache_path: Path,
    out_dir: Path,
    workers: int = MAX_WORKERS,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Run the full RR data preparation pipeline and baseline evaluation."""
    t_start = time.time()
    n_workers = clamp_workers(workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = out_dir / "_clean_tmp"

    t0 = time.time()
    cleaned = prepare_cleaned_spectra(train_path, mk_cache_path, clean_dir, max_rows=max_rows)
    meta = cleaned["meta"]
    t_clean = time.time() - t0

    t1 = time.time()
    truth_keys = meta["truth_inchikey14"].to_numpy()
    train_idx, val_idx = compute_strict_split(truth_keys, VAL_FRACTION, SEED)
    sids = meta["spectrum_id"].to_numpy()
    val_spectrum_ids = set(sids[val_idx].tolist())
    train_split_iks = set(truth_keys[train_idx].tolist())
    val_split_iks = set(truth_keys[val_idx].tolist())
    t_split = time.time() - t1

    t2 = time.time()
    train_structures = pl.read_parquet(train_structures_path)
    target_formulas = sorted(meta["formula"].unique().to_list())
    formula_pools_path = out_dir / "formula_pools.parquet"
    formula_pools_df = build_formula_pools(
        target_formulas,
        train_structures,
        candidate_pool_path,
        pubchem_dir,
        mk_cache_path,
        formula_pools_path,
        workers=n_workers,
    )
    t_formula = time.time() - t2

    t3 = time.time()
    unique_cands = collect_unique_candidates(meta, formula_pools_df)
    frag_stats = build_fragment_cache(unique_cands, out_dir / "fragments_cache", workers=n_workers)
    t_frag = time.time() - t3

    t4 = time.time()
    assemble_stats = assemble_split_blocks(
        cleaned["files"],
        formula_pools_path,
        val_spectrum_ids,
        train_split_iks,
        out_dir,
        workers=n_workers,
        seed=SEED,
    )
    t_assemble = time.time() - t4

    t5 = time.time()
    baseline = evaluate_baseline(out_dir / "val", out_dir / "fragments_cache", SEED, workers=n_workers)
    frag_dist = summarize_fragment_distribution(out_dir / "fragments_cache")
    t_eval = time.time() - t5

    return {
        "config": {
            "seed": SEED,
            "workers": n_workers,
            "max_peaks": MAX_PEAKS,
            "precursor_cut": PRECURSOR_CUT,
            "max_negatives": MAX_NEGATIVES,
            "max_frag_masses": MAX_FRAG_MASSES,
            "match_tol_da": MATCH_TOL,
            "h_shifts": H_SHIFTS.tolist(),
            "val_fraction": VAL_FRACTION,
            "max_rows": max_rows,
        },
        "counts": {
            "raw_spectra_read": cleaned["total_raw"],
            "dropped_empty_after_cut": cleaned["dropped_empty"],
            "kept_spectra": len(meta),
            "unique_truth_structures": len(train_split_iks) + len(val_split_iks),
            "train_truth_structures": len(train_split_iks),
            "val_truth_structures": len(val_split_iks),
            "unique_formulas": len(target_formulas),
            "unique_candidates": len(unique_cands),
            **{k: v for k, v in assemble_stats.items() if k not in ("neg_distribution", "candidate_source_counts")},
        },
        "split_verification": {
            "shared_truth_inchikey14": len(train_split_iks & val_split_iks),
            "val_spectra_with_neg_in_train_split": assemble_stats["val_spectra_with_neg_in_train_split"],
            "val_neg_in_train_split_pairs": assemble_stats["val_neg_in_train_split_pairs"],
            "val_neg_in_full_train_pairs": assemble_stats["val_neg_in_full_train_pairs"],
            "train_neg_in_full_train_pairs": assemble_stats["train_neg_in_full_train_pairs"],
        },
        "negatives_per_spectrum": assemble_stats["neg_distribution"],
        "candidate_source_counts": assemble_stats["candidate_source_counts"],
        "fragments_per_candidate": frag_dist,
        "fragment_cache_build": frag_stats,
        "baseline_val": baseline,
        "timings_seconds": {
            "clean_spectra": round(t_clean, 2),
            "split": round(t_split, 2),
            "formula_pools": round(t_formula, 2),
            "fragment_cache": round(t_frag, 2),
            "assemble_blocks": round(t_assemble, 2),
            "baseline_and_stats": round(t_eval, 2),
            "total": round(time.time() - t_start, 2),
        },
    }


FORMULA_COCO_CAP_V2 = 50
FORMULA_PC_POP_TARGET_V2 = 35
FORMULA_PC_UNI_TARGET_V2 = 35
PUBCHEM_PROBE_V2 = 85
POP_WEIGHT_CLIP = 22.0


def compute_formula_split(
    formulas: np.ndarray,
    forced_val_formulas: set[str],
    val_size: float = VAL_FRACTION,
    seed: int = SEED,
    truth_keys: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GroupShuffleSplit by formula (merged across shared truth_keys if given), forcing bench formulas into val."""
    if truth_keys is not None and len(truth_keys) == len(formulas):
        uniq_forms, f_codes = np.unique(formulas, return_inverse=True)
        parent = np.arange(len(uniq_forms), dtype=np.int64)

        def _uf_find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return int(x)

        first_f_by_key: dict[str, int] = {}
        for fc, tk in zip(f_codes.tolist(), truth_keys.tolist()):
            prev = first_f_by_key.get(tk)
            if prev is None:
                first_f_by_key[tk] = fc
            else:
                ra, rb = _uf_find(prev), _uf_find(fc)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

        group_ids = np.array([_uf_find(int(fc)) for fc in f_codes], dtype=np.int64)
        forced_groups = {_uf_find(i) for i, f in enumerate(uniq_forms.tolist()) if f in forced_val_formulas}
        forced_mask = np.isin(group_ids, list(forced_groups)) if forced_groups else np.zeros(len(formulas), dtype=bool)
    else:
        group_ids = formulas
        forced_mask = np.fromiter((f in forced_val_formulas for f in formulas), dtype=bool, count=len(formulas))

    forced_idx = np.flatnonzero(forced_mask)
    rem_idx = np.flatnonzero(~forced_mask)
    if len(rem_idx) > 0:
        rem_groups = group_ids[rem_idx]
        if len(np.unique(rem_groups)) >= 2:
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
            tr_rel, va_rel = next(splitter.split(rem_idx, groups=rem_groups))
            train_idx = np.sort(rem_idx[tr_rel])
            val_idx = np.sort(np.concatenate([forced_idx, rem_idx[va_rel]]))
        else:
            train_idx = rem_idx
            val_idx = forced_idx
    else:
        train_idx = np.empty(0, dtype=np.int64)
        val_idx = forced_idx
    train_forms = set(formulas[train_idx].tolist())
    val_forms = set(formulas[val_idx].tolist())
    overlap = train_forms & val_forms
    assert len(overlap) == 0, f"Leakage: {len(overlap)} shared formulas between train and val"
    return train_idx, val_idx


def _collect_one_formula_v2(item: tuple) -> list[tuple[str, str, str, str, bool, float, str]]:
    formula, exact_mass, coco_rows, cp_train_rows, train_smiles_list = item
    idx = _WORKER_CTX["index"]
    mk_map = _WORKER_CTX["mk_map"]
    train_iks = _WORKER_CTX["train_iks"]
    rng = np.random.default_rng(stable_seed(SEED, "v2", formula))
    seen_skels = _seed_train_skeletons(train_smiles_list)

    pc_pop_map: dict[str, float] = {}
    lo = hi = 0
    win_pop = np.empty(0, dtype=np.float32)
    if exact_mass is not None and 100.0 <= exact_mass <= 1500.0:
        lo = int(np.searchsorted(idx.mass, exact_mass - MASS_WINDOW_TOL, side="left"))
        hi = int(np.searchsorted(idx.mass, exact_mass + MASS_WINDOW_TOL, side="right"))
        if hi > lo:
            win_pop = idx.lsid[lo:hi].astype(np.float32) + idx.lpmid[lo:hi].astype(np.float32)
            if coco_rows or len(cp_train_rows) > 0:
                win_iks = idx.ik14[lo:hi]
                for j in range(hi - lo):
                    k_str = win_iks[j].decode()
                    p_val = float(win_pop[j])
                    if p_val > pc_pop_map.get(k_str, -1.0):
                        pc_pop_map[k_str] = p_val

    # pool[ik] = [smiles, source, in_train, pop, pool_role]
    pool: dict[str, list[Any]] = {}

    if coco_rows:
        valid_coco: list[tuple[str, str, bool, float]] = []
        seen_coco: set[str] = set()
        for cik, csmi in coco_rows:
            if "." in csmi:
                continue
            cmol = Chem.MolFromSmiles(csmi)
            if cmol is None:
                continue
            cmk = _resolve_candidate_key(cik, csmi, cmol, mk_map, seen_skels)
            if not cmk or cmk in seen_coco:
                continue
            seen_coco.add(cmk)
            pop_val = max(pc_pop_map.get(cik, 0.0), pc_pop_map.get(cmk, 0.0))
            valid_coco.append((cmk, csmi, cmk in train_iks, pop_val))

        if len(valid_coco) <= FORMULA_COCO_CAP_V2:
            chosen_coco = valid_coco
        else:
            half_c = FORMULA_COCO_CAP_V2 // 2
            cw = np.exp(np.clip(np.array([x[3] for x in valid_coco], dtype=np.float64), 0.0, POP_WEIGHT_CLIP))
            cp_idx = rng.choice(len(valid_coco), size=half_c, replace=False, p=cw / cw.sum())
            cp_set = set(cp_idx.tolist())
            rem_c = [i for i in range(len(valid_coco)) if i not in cp_set]
            cu_idx = rng.choice(rem_c, size=min(half_c, len(rem_c)), replace=False)
            chosen_coco = [valid_coco[int(i)] for i in np.concatenate([cp_idx, cu_idx])]
        for cmk, csmi, in_tr, pop_val in chosen_coco:
            pool[cmk] = [csmi, "coconut", in_tr, pop_val, "both"]

    n = hi - lo
    if n > 0:
        w = np.exp(np.clip(win_pop.astype(np.float64), 0.0, POP_WEIGHT_CLIP))
        p_prob = w / w.sum()
        k_pop_probe = min(n, PUBCHEM_PROBE_V2)
        pop_rows = lo + rng.choice(n, size=k_pop_probe, replace=False, p=p_prob)
        added_pop = 0
        for r in pop_rows:
            ri = int(r)
            pik = idx.ik14[ri].decode()
            psmi = idx.smiles_at(ri)
            if "." in psmi:
                continue
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None or rdMolDescriptors.CalcMolFormula(pmol) != formula:
                continue
            pmk = _resolve_candidate_key(pik, psmi, pmol, mk_map, seen_skels)
            if not pmk or pmk in pool:
                continue
            pool[pmk] = [psmi, "pubchem", pmk in train_iks, float(win_pop[ri - lo]), "pubchem_pop"]
            added_pop += 1
            if added_pop >= FORMULA_PC_POP_TARGET_V2:
                break

        k_uni_probe = min(n, PUBCHEM_PROBE_V2)
        uni_rows = lo + rng.choice(n, size=k_uni_probe, replace=False)
        added_uni = 0
        for r in uni_rows:
            ri = int(r)
            pik = idx.ik14[ri].decode()
            psmi = idx.smiles_at(ri)
            if "." in psmi:
                continue
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None or rdMolDescriptors.CalcMolFormula(pmol) != formula:
                continue
            pmk = _resolve_candidate_key(pik, psmi, pmol, mk_map, seen_skels)
            if not pmk:
                continue
            if pmk in pool:
                if pool[pmk][4] == "pubchem_pop":
                    pool[pmk][4] = "both"
                    added_uni += 1
                continue
            pool[pmk] = [psmi, "pubchem", pmk in train_iks, float(win_pop[ri - lo]), "pubchem_uni"]
            added_uni += 1
            if added_uni >= FORMULA_PC_UNI_TARGET_V2:
                break

    if len(pool) < MIN_FORMULA_POOL_FOR_FALLBACK and cp_train_rows:
        for pos in rng.permutation(len(cp_train_rows)):
            cik, csmi = cp_train_rows[int(pos)]
            if "." in csmi:
                continue
            cmk = mk_map.get(cik) or structure_key(csmi)
            if not cmk or cmk in pool:
                continue
            pop_val = max(pc_pop_map.get(cik, 0.0), pc_pop_map.get(cmk, 0.0))
            pool[cmk] = [csmi, "candidate_pool", cmk in train_iks, pop_val, "fallback"]
            if len(pool) >= MIN_FORMULA_POOL_FOR_FALLBACK:
                break

    return [(formula, ik, v[0], v[1], v[2], float(v[3]), v[4]) for ik, v in pool.items()]


def _collect_formula_batch_v2(batch: list[tuple]) -> list[tuple[str, str, str, str, bool, float, str]]:
    out: list[tuple[str, str, str, str, bool, float, str]] = []
    for item in batch:
        out.extend(_collect_one_formula_v2(item))
    return out


def build_formula_pools_v2(
    target_formulas: list[str],
    train_structures: pl.DataFrame,
    candidate_pool_path: Path,
    pubchem_dir: Path,
    mk_cache_path: Path,
    out_path: Path,
    workers: int = MAX_WORKERS,
    train_split_iks: set[str] | None = None,
) -> pl.DataFrame:
    """Build v2 per-formula isomer pools with PubChem popularity and uniform subsets."""
    if out_path.exists():
        return pl.read_parquet(out_path)
    part_dir = out_path.parent / "formula_pool_parts_v2"
    part_dir.mkdir(parents=True, exist_ok=True)
    existing_parts: list[pl.DataFrame] = []
    done_formulas: set[str] = set()
    for p in sorted(part_dir.glob("part_*.parquet")):
        df_p = pl.read_parquet(p)
        existing_parts.append(df_p)
        done_formulas.update(df_p["formula"].unique().to_list())

    remaining = sorted(set(target_formulas) - done_formulas)
    schema = {
        "formula": pl.String,
        "inchikey14": pl.String,
        "smiles": pl.String,
        "source": pl.String,
        "in_train": pl.Boolean,
        "pop": pl.Float32,
        "pool_role": pl.String,
    }
    if remaining:
        mk_map = load_match_key_map(mk_cache_path)
        items, default_train_iks = _prepare_formula_items(remaining, train_structures, candidate_pool_path, mk_map)
        train_iks = sorted(train_split_iks) if train_split_iks is not None else default_train_iks
        n_workers = clamp_workers(workers)
        batch_size = max(10, min(FORMULA_BATCH_SIZE, len(items) // max(1, n_workers * 4)))
        batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
        next_part = len(existing_parts)
        if n_workers == 1:
            _worker_init_formula(str(pubchem_dir), str(mk_cache_path), train_iks)
            for batch in batches:
                df_p = pl.DataFrame(_collect_formula_batch_v2(batch), schema=schema, orient="row")
                df_p.write_parquet(part_dir / f"part_{next_part:04d}.parquet")
                existing_parts.append(df_p)
                next_part += 1
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_worker_init_formula,
                initargs=(str(pubchem_dir), str(mk_cache_path), train_iks),
            ) as pool:
                for b_idx, rows in enumerate(pool.map(_collect_formula_batch_v2, batches), 1):
                    df_p = pl.DataFrame(rows, schema=schema, orient="row")
                    df_p.write_parquet(part_dir / f"part_{next_part:04d}.parquet")
                    existing_parts.append(df_p)
                    next_part += 1
                    if b_idx % 10 == 0 or b_idx == len(batches):
                        print(f"  [formula_pools_v2] batch {b_idx}/{len(batches)}", flush=True)

    full_df = pl.concat(existing_parts) if existing_parts else pl.DataFrame(schema=schema)
    tmp = out_path.with_suffix(".parquet.tmp")
    full_df.write_parquet(tmp)
    tmp.replace(out_path)
    return full_df


def _canon_worker_init() -> None:
    RDLogger.DisableLog("rdApp.*")
    _get_taut_enumerator()


def _canon_worker_batch(pairs: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    return [(ik, *canonicalize_smiles_and_noniso(smi)) for ik, smi in pairs]


def build_fragment_cache_v2(
    candidates: list[tuple[str, str]],
    cache_dir: Path,
    seed_cache_dir: Path | None = None,
    workers: int = MAX_WORKERS,
) -> tuple[dict[str, int], dict[str, str]]:
    """Tautomer-canonicalize candidate SMILES, reuse unchanged seed fragment masses, and compute missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache_dir.glob("part_*.parquet"))
    if existing:
        canon_map: dict[str, str] = {}
        for p in existing:
            d = pl.read_parquet(p, columns=["inchikey14", "smiles"])
            for ik, smi in d.iter_rows():
                canon_map[ik] = smi
        missing_input = [(ik, canon_map.get(ik, smi)) for ik, smi in candidates if ik not in canon_map]
        if not missing_input:
            return {"cached_before": len(canon_map), "reused_from_seed": 0, "newly_computed": 0, "total_unique": len(canon_map)}, canon_map

    dedup: list[tuple[str, str]] = []
    seen_in: set[str] = set()
    for ik, smi in candidates:
        if ik not in seen_in:
            seen_in.add(ik)
            dedup.append((ik, smi))

    canon_tmp_dir = cache_dir.parent / "_canon_tmp"
    canon_tmp_dir.mkdir(parents=True, exist_ok=True)
    canon_results_map: dict[str, tuple[str, str]] = {}
    existing_canon_parts = sorted(canon_tmp_dir.glob("part_*.parquet"))
    for cp in existing_canon_parts:
        dc = pl.read_parquet(cp)
        for ik, noniso, canon in dc.iter_rows():
            canon_results_map[ik] = (noniso, canon)

    todo_dedup = [(ik, smi) for ik, smi in dedup if ik not in canon_results_map]
    n_workers = clamp_workers(workers)
    if todo_dedup:
        if n_workers == 1 or len(todo_dedup) < 500:
            _canon_worker_init()
            for ik, noniso, canon in _canon_worker_batch(todo_dedup):
                canon_results_map[ik] = (noniso, canon)
        else:
            perm = np.random.default_rng(SEED).permutation(len(todo_dedup))
            shuffled_todo = [todo_dedup[int(i)] for i in perm]
            sub_sz = 2000
            chunks = [shuffled_todo[i : i + sub_sz] for i in range(0, len(shuffled_todo), sub_sz)]
            next_cp = len(existing_canon_parts)
            buf_rows: list[tuple[str, str, str]] = []
            t_canon0 = time.time()
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_canon_worker_init) as pool:
                for b_idx, res in enumerate(pool.map(_canon_worker_batch, chunks), 1):
                    for ik, noniso, canon in res:
                        canon_results_map[ik] = (noniso, canon)
                    buf_rows.extend(res)
                    if len(buf_rows) >= 40_000 or b_idx == len(chunks):
                        tmp_cp = canon_tmp_dir / f"part_{next_cp:04d}.parquet.tmp"
                        fin_cp = canon_tmp_dir / f"part_{next_cp:04d}.parquet"
                        pl.DataFrame(
                            buf_rows,
                            schema={"inchikey14": pl.String, "noniso": pl.String, "canon": pl.String},
                            orient="row",
                        ).write_parquet(tmp_cp)
                        tmp_cp.replace(fin_cp)
                        next_cp += 1
                        buf_rows.clear()
                    if b_idx % 10 == 0 or b_idx == len(chunks):
                        dt = max(1e-6, time.time() - t_canon0)
                        print(
                            f"  [canonicalize] {len(canon_results_map)}/{len(dedup)} SMILES ({dt:.1f}s)",
                            flush=True,
                        )

    canon_results = [(ik, *canon_results_map[ik]) for ik, _ in dedup]
    canon_map = {ik: canon for ik, _, canon in canon_results}
    raw_map = dict(dedup)
    unchanged_rows = [
        (ik, raw_map[ik], canon)
        for ik, noniso, canon in canon_results
        if canon == noniso
    ]

    reused_count = 0
    if not existing and seed_cache_dir is not None and seed_cache_dir.is_dir() and unchanged_rows:
        unchanged_df = pl.DataFrame(
            unchanged_rows,
            schema={"inchikey14": pl.String, "raw_smiles": pl.String, "canon_smiles": pl.String},
            orient="row",
        )
        next_part = 0
        seed_parts = sorted(seed_cache_dir.glob("part_*.parquet"))
        buf_dfs: list[pl.DataFrame] = []
        buf_rows = 0
        for sp in seed_parts:
            df_s = (
                pl.read_parquet(sp)
                .join(unchanged_df, on="inchikey14", how="inner")
                .filter(pl.col("smiles") == pl.col("raw_smiles"))
                .select([
                    pl.col("inchikey14"),
                    pl.col("canon_smiles").alias("smiles"),
                    pl.col("neutral_masses"),
                    pl.col("n_neutral_frags"),
                ])
            )
            if len(df_s) == 0:
                continue
            reused_count += len(df_s)
            buf_dfs.append(df_s)
            buf_rows += len(df_s)
            if buf_rows >= FRAG_BATCH_SIZE:
                tmp_p = cache_dir / f"part_{next_part:04d}.parquet.tmp"
                fin_p = cache_dir / f"part_{next_part:04d}.parquet"
                pl.concat(buf_dfs).write_parquet(tmp_p)
                tmp_p.replace(fin_p)
                next_part += 1
                buf_dfs.clear()
                buf_rows = 0
        if buf_dfs:
            tmp_p = cache_dir / f"part_{next_part:04d}.parquet.tmp"
            fin_p = cache_dir / f"part_{next_part:04d}.parquet"
            pl.concat(buf_dfs).write_parquet(tmp_p)
            tmp_p.replace(fin_p)
        print(f"  [fragment_cache_v2] reused {reused_count} unchanged entries from {seed_cache_dir}", flush=True)

    canon_pairs = [(ik, canon) for ik, _, canon in canon_results]
    frag_stats = build_fragment_cache(canon_pairs, cache_dir, workers=n_workers)
    frag_stats["reused_from_seed"] = reused_count
    frag_stats["tautomer_changed_in_canon"] = len(canon_results) - len(unchanged_rows)
    import shutil

    shutil.rmtree(canon_tmp_dir, ignore_errors=True)
    return frag_stats, canon_map


def select_candidates_for_spectrum_v2(
    spectrum_id: int,
    truth_ik14: str,
    truth_in_train_split: bool,
    pool_entries: list[tuple[str, str, bool, bool, float, str]],
    max_negatives: int = MAX_NEGATIVES,
    seed: int = SEED,
) -> tuple[int, int, int, bool, bool, list[str], list[str], list[bool], list[bool], list[str]]:
    """Select up to 49 negatives: half by PubChem popularity, half uniform, from PubChem + COCONUT."""
    rng = np.random.default_rng([seed, int(spectrum_id)])
    eligible = [e for e in pool_entries if e[0] != truth_ik14 and (truth_in_train_split or not e[3])]

    if len(eligible) <= max_negatives:
        negs = [(e, "all") for e in eligible]
    else:
        k_pop = (max_negatives // 2) + (int(spectrum_id) & 1)
        k_uni = max_negatives - k_pop

        pop_elig = [i for i, e in enumerate(eligible) if e[5] != "fallback"]
        if len(pop_elig) < k_pop:
            pop_elig = list(range(len(eligible)))
        pops = np.array([eligible[i][4] for i in pop_elig], dtype=np.float64)
        w = np.exp(np.clip(pops, 0.0, POP_WEIGHT_CLIP))
        p_prob = w / w.sum()
        chosen_pop_rel = rng.choice(len(pop_elig), size=k_pop, replace=False, p=p_prob)
        chosen_pop_idx = [pop_elig[int(r)] for r in chosen_pop_rel]
        picked_set = set(chosen_pop_idx)

        uni_primary = [i for i, e in enumerate(eligible) if i not in picked_set and e[5] in ("both", "pubchem_uni")]
        if len(uni_primary) >= k_uni:
            chosen_uni_idx = [uni_primary[int(r)] for r in rng.choice(len(uni_primary), size=k_uni, replace=False)]
        else:
            chosen_uni_idx = list(uni_primary)
            used_set = picked_set | set(chosen_uni_idx)
            need = k_uni - len(chosen_uni_idx)
            rem_pc = [i for i, e in enumerate(eligible) if i not in used_set and e[5] != "fallback"]
            if len(rem_pc) >= need:
                chosen_uni_idx.extend(rem_pc[int(r)] for r in rng.choice(len(rem_pc), size=need, replace=False))
            else:
                chosen_uni_idx.extend(rem_pc)
                used_set |= set(rem_pc)
                rem_all = [i for i in range(len(eligible)) if i not in used_set]
                still_need = k_uni - len(chosen_uni_idx)
                if rem_all and still_need > 0:
                    chosen_uni_idx.extend(
                        rem_all[int(r)] for r in rng.choice(len(rem_all), size=min(still_need, len(rem_all)), replace=False)
                    )
        negs = [(eligible[i], "pop") for i in chosen_pop_idx] + [(eligible[i], "uni") for i in chosen_uni_idx]

    items = [((truth_ik14, "train", True, truth_in_train_split, 0.0, "truth"), "truth")] + negs
    perm = rng.permutation(len(items))
    shuffled = [items[int(p)] for p in perm]
    truth_index = int(np.flatnonzero(perm == 0)[0])

    cand_iks = [x[0][0] for x in shuffled]
    cand_srcs = [x[0][1] for x in shuffled]
    cand_in_train = [bool(x[0][2]) for x in shuffled]
    cand_in_train_split = [bool(x[0][3]) for x in shuffled]
    cand_modes = [x[1] for x in shuffled]
    has_val_neg_in_train = any(x[0][3] and x[0][0] != truth_ik14 for x in shuffled)
    n_neg = len(negs)
    return (
        truth_index,
        len(shuffled),
        n_neg,
        n_neg < LOW_NEGATIVES_THRESHOLD,
        has_val_neg_in_train,
        cand_iks,
        cand_srcs,
        cand_in_train,
        cand_in_train_split,
        cand_modes,
    )


def _block_schema_v2() -> dict[str, pl.DataType]:
    return {
        **_block_schema(),
        "candidate_sampling_mode": pl.List(pl.String),
    }


def _flush_block_v2(rows: list[tuple], out_dir: Path, part_idx: int) -> int:
    if not rows:
        return part_idx
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"part_{part_idx:04d}.parquet.tmp"
    final = out_dir / f"part_{part_idx:04d}.parquet"
    pl.DataFrame(rows, schema=_block_schema_v2(), orient="row").write_parquet(tmp)
    tmp.replace(final)
    return part_idx + 1


def _build_pool_lookup_v2(
    formula_pools_df: pl.DataFrame,
    train_split_iks: set[str],
) -> dict[str, list[tuple[str, str, bool, bool, float, str]]]:
    pool_by_form: dict[str, list[tuple[str, str, bool, bool, float, str]]] = {}
    cols = ["formula", "inchikey14", "source", "in_train", "pop", "pool_role"]
    for form, ik, src, in_tr, pop, role in formula_pools_df.select(cols).iter_rows():
        pool_by_form.setdefault(form, []).append((ik, src, bool(in_tr), ik in train_split_iks, float(pop), str(role)))
    return pool_by_form


def _worker_init_assemble_v2(
    formula_pools_path: str,
    train_split_iks_list: list[str],
    val_sids_list: list[int],
    canon_smiles_items: list[tuple[str, str]],
) -> None:
    df = pl.read_parquet(formula_pools_path)
    tr_set = set(train_split_iks_list)
    _WORKER_CTX["pool_by_form_v2"] = _build_pool_lookup_v2(df, tr_set)
    _WORKER_CTX["val_sids"] = set(val_sids_list)
    _WORKER_CTX["canon_smiles_map"] = dict(canon_smiles_items)


def _assemble_one_clean_file_v2(args: tuple[str, int, str, str, int]) -> dict[str, Any]:
    clean_file, part_idx, train_dir_str, val_dir_str, seed = args
    pool_by_form = _WORKER_CTX["pool_by_form_v2"]
    val_sids = _WORKER_CTX["val_sids"]
    canon_map = _WORKER_CTX["canon_smiles_map"]
    train_buf: list[tuple] = []
    val_buf: list[tuple] = []
    neg_counts: list[int] = []
    src_counts = {"coconut": 0, "pubchem": 0, "candidate_pool": 0, "train": 0}
    mode_counts = {"truth": 0, "pop": 0, "uni": 0, "all": 0}
    train_formulas: set[str] = set()
    val_formulas: set[str] = set()
    train_truth_iks: set[str] = set()
    val_truth_iks: set[str] = set()
    train_neg_iks: set[str] = set()
    val_neg_iks: set[str] = set()

    stats: dict[str, Any] = {
        "n_train_spectra": 0,
        "n_val_spectra": 0,
        "n_low_negatives_train": 0,
        "n_low_negatives_val": 0,
        "val_spectra_with_neg_in_train_split": 0,
        "val_neg_in_train_split_pairs": 0,
        "val_neg_in_full_train_pairs": 0,
        "train_neg_in_full_train_pairs": 0,
    }
    df = pl.read_parquet(clean_file)
    for sid, pol, prec, add, form, pmz, pint, tsmi, tik in df.iter_rows():
        is_val = sid in val_sids
        canon_tsmi = canon_map.get(tik, tsmi)
        tidx, nc, nneg, low_neg, val_neg_tr, ciks, csrcs, cint, cints, cmodes = select_candidates_for_spectrum_v2(
            sid, tik, not is_val, pool_by_form.get(form, []), MAX_NEGATIVES, seed
        )
        row = (
            sid, pol, prec, add, form, pmz, pint, canon_tsmi, tik,
            tidx, nc, nneg, low_neg, val_neg_tr, ciks, csrcs, cint, cints, cmodes,
        )
        neg_counts.append(nneg)
        for s in csrcs:
            src_counts[s] = src_counts.get(s, 0) + 1
        for m in cmodes:
            mode_counts[m] = mode_counts.get(m, 0) + 1
        n_full = sum(1 for i, f in enumerate(cint) if f and i != tidx)
        n_tr_sp = sum(1 for i, f in enumerate(cints) if f and i != tidx)
        negs_here = [ik for i, ik in enumerate(ciks) if i != tidx]
        if is_val:
            stats["n_val_spectra"] += 1
            stats["n_low_negatives_val"] += int(low_neg)
            stats["val_spectra_with_neg_in_train_split"] += int(val_neg_tr)
            stats["val_neg_in_train_split_pairs"] += n_tr_sp
            stats["val_neg_in_full_train_pairs"] += n_full
            val_formulas.add(form)
            val_truth_iks.add(tik)
            val_neg_iks.update(negs_here)
            val_buf.append(row)
        else:
            stats["n_train_spectra"] += 1
            stats["n_low_negatives_train"] += int(low_neg)
            stats["train_neg_in_full_train_pairs"] += n_full
            train_formulas.add(form)
            train_truth_iks.add(tik)
            train_neg_iks.update(negs_here)
            train_buf.append(row)

    _flush_block_v2(train_buf, Path(train_dir_str), part_idx)
    _flush_block_v2(val_buf, Path(val_dir_str), part_idx)
    stats["neg_counts"] = neg_counts
    stats["src_counts"] = src_counts
    stats["mode_counts"] = mode_counts
    stats["train_formulas"] = train_formulas
    stats["val_formulas"] = val_formulas
    stats["train_truth_iks"] = train_truth_iks
    stats["val_truth_iks"] = val_truth_iks
    stats["train_neg_iks"] = train_neg_iks
    stats["val_neg_iks"] = val_neg_iks
    return stats


def assemble_split_blocks_v2(
    clean_files: list[Path],
    formula_pools_path: Path,
    val_spectrum_ids: set[int],
    train_split_iks: set[str],
    canon_smiles_map: dict[str, str],
    out_root: Path,
    workers: int = MAX_WORKERS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Assemble v2 candidate lists and verify zero formula/negative overlap between train and val."""
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    for d in (train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("part_*.parquet"):
            old.unlink()

    tasks = [(str(f), idx, str(train_dir), str(val_dir), seed) for idx, f in enumerate(clean_files)]
    n_workers = 1 if len(tasks) <= 1 or workers <= 1 else clamp_workers(workers)
    train_iks_list = list(train_split_iks)
    val_sids_list = list(val_spectrum_ids)
    canon_items = list(canon_smiles_map.items())

    if n_workers == 1:
        _worker_init_assemble_v2(str(formula_pools_path), train_iks_list, val_sids_list, canon_items)
        parts_stats = [_assemble_one_clean_file_v2(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init_assemble_v2,
            initargs=(str(formula_pools_path), train_iks_list, val_sids_list, canon_items),
        ) as pool:
            parts_stats = list(pool.map(_assemble_one_clean_file_v2, tasks))

    totals = {
        "n_train_spectra": 0,
        "n_val_spectra": 0,
        "n_low_negatives_train": 0,
        "n_low_negatives_val": 0,
        "val_spectra_with_neg_in_train_split": 0,
        "val_neg_in_train_split_pairs": 0,
        "val_neg_in_full_train_pairs": 0,
        "train_neg_in_full_train_pairs": 0,
    }
    neg_counts: list[int] = []
    src_counts = {"coconut": 0, "pubchem": 0, "candidate_pool": 0, "train": 0}
    mode_counts = {"truth": 0, "pop": 0, "uni": 0, "all": 0}
    tr_f: set[str] = set()
    va_f: set[str] = set()
    tr_t: set[str] = set()
    va_t: set[str] = set()
    tr_n: set[str] = set()
    va_n: set[str] = set()
    for st in parts_stats:
        for k in totals:
            totals[k] += st[k]
        neg_counts.extend(st["neg_counts"])
        for s, c in st["src_counts"].items():
            src_counts[s] = src_counts.get(s, 0) + c
        for m, c in st["mode_counts"].items():
            mode_counts[m] = mode_counts.get(m, 0) + c
        tr_f.update(st["train_formulas"])
        va_f.update(st["val_formulas"])
        tr_t.update(st["train_truth_iks"])
        va_t.update(st["val_truth_iks"])
        tr_n.update(st["train_neg_iks"])
        va_n.update(st["val_neg_iks"])

    totals["neg_distribution"] = _summarize_distribution(neg_counts)
    totals["candidate_source_counts"] = src_counts
    totals["candidate_sampling_mode_counts"] = mode_counts
    totals["shared_formulas"] = len(tr_f & va_f)
    totals["shared_truth_inchikey14"] = len(tr_t & va_t)
    totals["shared_negatives_inchikey14"] = len(tr_n & va_n)
    totals["shared_all_candidates_inchikey14"] = len((tr_t | tr_n) & (va_t | va_n))
    totals["train_formulas_count"] = len(tr_f)
    totals["val_formulas_count"] = len(va_f)
    totals["train_unique_negatives"] = len(tr_n)
    totals["val_unique_negatives"] = len(va_n)
    totals["val_formulas_set"] = va_f
    return totals


def run_pipeline_v2(
    train_path: Path,
    train_structures_path: Path,
    candidate_pool_path: Path,
    pubchem_dir: Path,
    mk_cache_path: Path,
    validation_queries_path: Path,
    forced_val_formulas: set[str],
    out_dir: Path,
    seed_frag_cache_dir: Path | None = None,
    workers: int = MAX_WORKERS,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Run v2 data preparation: training_mask, formula split, pop+uniform negatives, canonical SMILES."""
    from src.validation import training_mask

    t_start = time.time()
    n_workers = clamp_workers(workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = out_dir / "_clean_tmp"

    t0 = time.time()
    mk_map = load_match_key_map(mk_cache_path)
    val_queries = pl.read_parquet(validation_queries_path)
    train_iks_col = pl.read_parquet(train_path, columns=["inchikey14"])
    keep_row_mask = training_mask(train_iks_col, val_queries, mk_map)
    del train_iks_col
    cleaned = prepare_cleaned_spectra(
        train_path, mk_cache_path, clean_dir, max_rows=max_rows, keep_row_mask=keep_row_mask
    )
    meta = cleaned["meta"]
    t_clean = time.time() - t0

    t1 = time.time()
    formulas_arr = meta["formula"].to_numpy()
    truth_keys = meta["truth_inchikey14"].to_numpy()
    train_idx, val_idx = compute_formula_split(
        formulas_arr, forced_val_formulas, VAL_FRACTION, SEED, truth_keys=truth_keys
    )
    sids = meta["spectrum_id"].to_numpy()
    val_spectrum_ids = set(sids[val_idx].tolist())
    train_split_iks = set(truth_keys[train_idx].tolist())
    val_split_iks = set(truth_keys[val_idx].tolist())
    train_split_formulas = set(formulas_arr[train_idx].tolist())
    val_split_formulas = set(formulas_arr[val_idx].tolist())
    assert len(train_split_formulas & val_split_formulas) == 0
    assert len(train_split_iks & val_split_iks) == 0
    if max_rows is None:
        assert forced_val_formulas <= val_split_formulas, "Missing forced T-102 bench formulas in val split"
    t_split = time.time() - t1

    t2 = time.time()
    train_structures = pl.read_parquet(train_structures_path)
    target_formulas = sorted(meta["formula"].unique().to_list())
    formula_pools_path = out_dir / "formula_pools.parquet"
    formula_pools_df = build_formula_pools_v2(
        target_formulas,
        train_structures,
        candidate_pool_path,
        pubchem_dir,
        mk_cache_path,
        formula_pools_path,
        workers=n_workers,
        train_split_iks=train_split_iks,
    )
    t_formula = time.time() - t2

    t3 = time.time()
    unique_cands = collect_unique_candidates(meta, formula_pools_df)
    frag_stats, canon_smiles_map = build_fragment_cache_v2(
        unique_cands, out_dir / "fragments_cache", seed_cache_dir=seed_frag_cache_dir, workers=n_workers
    )
    t_frag = time.time() - t3

    t4 = time.time()
    assemble_stats = assemble_split_blocks_v2(
        cleaned["files"],
        formula_pools_path,
        val_spectrum_ids,
        train_split_iks,
        canon_smiles_map,
        out_dir,
        workers=n_workers,
        seed=SEED,
    )
    t_assemble = time.time() - t4

    assert assemble_stats["shared_formulas"] == 0, f"Shared formulas: {assemble_stats['shared_formulas']}"
    assert assemble_stats["shared_truth_inchikey14"] == 0
    assert assemble_stats["shared_negatives_inchikey14"] == 0, f"Shared negatives: {assemble_stats['shared_negatives_inchikey14']}"
    assert assemble_stats["shared_all_candidates_inchikey14"] == 0
    assert assemble_stats["val_neg_in_train_split_pairs"] == 0

    t5 = time.time()
    baseline = evaluate_baseline(out_dir / "val", out_dir / "fragments_cache", SEED, workers=n_workers)
    frag_dist = summarize_fragment_distribution(out_dir / "fragments_cache")
    t_eval = time.time() - t5

    skip_keys = {"neg_distribution", "candidate_source_counts", "candidate_sampling_mode_counts", "val_formulas_set"}
    return {
        "config": {
            "version": "v2",
            "seed": SEED,
            "workers": n_workers,
            "max_peaks": MAX_PEAKS,
            "precursor_cut": PRECURSOR_CUT,
            "max_negatives": MAX_NEGATIVES,
            "max_frag_masses": MAX_FRAG_MASSES,
            "match_tol_da": MATCH_TOL,
            "h_shifts": H_SHIFTS.tolist(),
            "val_fraction": VAL_FRACTION,
            "split_by": "formula",
            "training_mask_applied": True,
            "canonicalize_tautomer_smiles": True,
            "forced_val_formulas_count": len(forced_val_formulas),
            "negative_sampling": "50pct_pubchem_exp_pop_50pct_uniform",
            "max_rows": max_rows,
        },
        "counts": {
            "raw_spectra_read": cleaned["total_raw"],
            "dropped_by_training_mask": cleaned["dropped_masked"],
            "dropped_empty_after_cut": cleaned["dropped_empty"],
            "kept_spectra": len(meta),
            "unique_truth_structures": len(train_split_iks) + len(val_split_iks),
            "train_truth_structures": len(train_split_iks),
            "val_truth_structures": len(val_split_iks),
            "unique_formulas": len(target_formulas),
            "unique_candidates": len(unique_cands),
            **{k: v for k, v in assemble_stats.items() if k not in skip_keys},
        },
        "split_verification": {
            "shared_formulas": assemble_stats["shared_formulas"],
            "shared_truth_inchikey14": assemble_stats["shared_truth_inchikey14"],
            "shared_negatives_inchikey14": assemble_stats["shared_negatives_inchikey14"],
            "shared_all_candidates_inchikey14": assemble_stats["shared_all_candidates_inchikey14"],
            "val_spectra_with_neg_in_train_split": assemble_stats["val_spectra_with_neg_in_train_split"],
            "val_neg_in_train_split_pairs": assemble_stats["val_neg_in_train_split_pairs"],
            "forced_bench_formulas_in_val": len(forced_val_formulas & assemble_stats["val_formulas_set"]),
            "forced_bench_formulas_total": len(forced_val_formulas),
            "validation_queries_rows_excluded": int((~keep_row_mask).sum()),
        },
        "negatives_per_spectrum": assemble_stats["neg_distribution"],
        "candidate_source_counts": assemble_stats["candidate_source_counts"],
        "candidate_sampling_mode_counts": assemble_stats["candidate_sampling_mode_counts"],
        "fragments_per_candidate": frag_dist,
        "fragment_cache_build": frag_stats,
        "baseline_val": baseline,
        "timings_seconds": {
            "clean_spectra": round(t_clean, 2),
            "split": round(t_split, 2),
            "formula_pools": round(t_formula, 2),
            "fragment_cache": round(t_frag, 2),
            "assemble_blocks": round(t_assemble, 2),
            "baseline_and_stats": round(t_eval, 2),
            "total": round(time.time() - t_start, 2),
        },
    }
